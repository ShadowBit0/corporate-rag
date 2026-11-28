import re
from asyncio import to_thread
from dataclasses import asdict, dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import Engine, select

from app.config import Settings
from app.db import messages, sessions, uid, write
from app.embedding import EmbeddingError
from app.expert import enqueue
from app.indexing import revision
from app.llm import Action, Decision, FieldName, Llama, LLMError
from app.retrieval import Result, Retriever, Source, applicable, corpus_info

MAX_CLARIFICATIONS = 3
UNKNOWN = {"не знаю", "unknown", "not sure", "i don't know"}
DEPARTMENT_ALIASES = {"department": "departments"}
DURATION_QUESTION = re.compile(
    r"^\s*(?:через\s+сколько|сколько\s+(?:дней|часов|недель|месяцев)|"
    r"како[вй]\s+(?:(?:установленный|предельный|допустимый|максимальный|минимальный|"
    r"нормативный)\s+){0,2}срок|"
    r"how\s+(?:long|many\s+(?:days|hours|weeks|months))|what\s+is\s+the\s+deadline)\b",
    re.I,
)
PERMISSION_QUESTION = re.compile(
    r"^\s*(?:можно\s+ли|разрешено\s+ли|допускается\s+ли|can\s+(?:we|i)|"
    r"is\s+it\s+(?:allowed|permitted))\b",
    re.I,
)
PERMISSION_EVIDENCE = re.compile(
    r"\b(?:запрещ\w*|разреш\w*|исключени\w*|не\s+(?:допуска\w*|мо[гж]\w*)|"
    r"prohibit\w*|permitted|allowed|exception|must\s+not|may\s+not)\b",
    re.I,
)
DURATION_EVIDENCE = re.compile(
    r"\b(?:день|дня|дней|дни|суток|сутки|час(?:а|ов|ы)?|недел\w*|месяц\w*|"
    r"минут\w*|days?|hours?|weeks?|months?|minutes?)\b|"
    r"срок(?:а)?\s+не\s+(?:установлен\w*|предусмотрен\w*)|"
    r"no\s+(?:fixed\s+)?(?:deadline|time\s+limit)|"
    r"(?:до|не\s+позднее)\s+\d{1,2}[./-]\d{1,2}",
    re.I,
)
QUESTIONS = {
    "department": (
        "К какой дирекции относится проект? Если их несколько, перечислите через запятую.",
        "Which department is involved? List multiple departments separated by commas.",
    ),
    "role": ("Какую роль вы выполняете в этой ситуации?", "What is your role in this situation?"),
    "project_type": ("К какому типу относится проект?", "What type of project is this?"),
    "has_contract": ("Договор уже подписан?", "Has the contract been signed?"),
    "circumstances": (
        "Какие обстоятельства проекта уже известны?",
        "What project circumstances are already known?",
    ),
}
NOTES = {
    "ANSWER": ("Применимые положения", "Applicable passages"),
    "MULTI_CONTEXT": ("Положения по дирекциям", "Passages by department"),
    "PARTIAL": (
        "Удалось подтвердить только часть ответа.",
        "Only part of the answer is supported.",
    ),
    "CONFLICT": (
        "В источниках найдены противоречащие друг другу положения.",
        "The sources contain conflicting requirements.",
    ),
    "ESCALATE": (
        "В базе знаний не найдено достаточного ответа.",
        "The knowledge base has no sufficient answer.",
    ),
    "FIND_DOCUMENT": ("Документы по запросу", "Matching documents"),
    "OUT_OF_SCOPE": (
        "Этот вопрос выходит за пределы доступной нормативной базы.",
        "This question is outside the available policy knowledge base.",
    ),
    "TECHNICAL_ERROR": (
        "Обработку не удалось завершить. Попробуйте позже.",
        "The request could not be completed. Please try again later.",
    ),
    "CORPUS_UNAVAILABLE": (
        "В базе пока нет проиндексированных регламентов.",
        "No regulations have been indexed yet.",
    ),
    "LLM_DISABLED": ("Генерация ответов отключена в настройках.", "Answer generation is disabled."),
    "STALE": (
        "Идёт обновление базы или последнее обновление завершилось ошибкой.",
        "The knowledge base is updating or its latest update failed.",
    ),
    "NO_EVIDENCE": (
        "Достаточных подтверждений для ответа нет.",
        "There is insufficient supporting evidence.",
    ),
    "OCR": (
        "Проверьте распознанный текст по оригиналу.",
        "Check the recognized text against the original.",
    ),
}


class MessageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    mode: Literal["auto", "question", "clarification", "followup"] = "question"
    departments: list[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    ] = Field(default_factory=list, max_length=8)


@dataclass
class Situation:
    question: str
    id: str = field(default_factory=uid)
    context: dict = field(default_factory=dict)
    clarification_count: int = 0
    pending: FieldName | None = None


def english(question: str) -> bool:
    return len(re.findall("[A-Za-z]", question)) > len(re.findall("[А-Яа-яЁё]", question))


def known_departments(values: list[str], departments: list[str]) -> list[str]:
    names = {name.casefold(): name for name in departments}
    return list(
        dict.fromkeys(names[value.casefold()] for value in values if value.casefold() in names)
    )


def accept_clarification(situation: Situation, text: str, departments: list[str]) -> bool:
    key = situation.pending
    value = text.strip()
    if len(value) > 400:
        return False
    if key == "department":
        if value.casefold() in UNKNOWN:
            situation.context["department_unknown"] = True
        else:
            parts = [item.strip() for item in re.split("[,;\n]+", value) if item.strip()]
            confirmed = known_departments(parts, departments)
            if not confirmed or len(confirmed) != len(parts) or len(parts) > 8:
                return False
            situation.context["departments"] = confirmed
    elif key == "has_contract":
        if value.casefold() not in UNKNOWN | {"да", "нет", "yes", "no"}:
            return False
        situation.context[key] = (
            "unknown" if value.casefold() in UNKNOWN else value.casefold() in {"да", "yes"}
        )
    else:
        situation.context[key] = "unknown" if value.casefold() in UNKNOWN else value
    situation.pending = None
    return True


def clarification(key: FieldName, departments: list[str], language: bool) -> dict:
    options = []
    if key == "department":
        options = departments
    elif key == "has_contract":
        options = ["Yes", "No"] if language else ["Да", "Нет"]
    if options:
        options = [*options, "I don't know" if language else "Не знаю"]
    return {"field": key, "question": QUESTIONS[key][language], "options": options}


def validate(
    decision: Decision,
    supplied: list[Source],
    situation: Situation,
    result: Result,
) -> tuple[Action, list[Source], bool]:
    action = decision.action
    if any(index < 1 or index > len(supplied) for index in decision.evidence):
        return Action.PARTIAL, [], False
    evidence = [supplied[index - 1] for index in dict.fromkeys(decision.evidence)]
    evidence = [source for source in evidence if applicable(source, situation.context)]
    if action == Action.CLARIFY:
        key = decision.field
        if key is None and decision.material_gap and not evidence:
            return Action.ESCALATE, [], True
        has_field = key is not None and (
            DEPARTMENT_ALIASES.get(key, key) in situation.context
            or (
                key == "department"
                and (situation.context.get("department_unknown") or not result.departments)
            )
        )
        if key and not has_field and situation.clarification_count < MAX_CLARIFICATIONS:
            return action, [], False
        return Action.PARTIAL, [], False
    if action in {Action.OUT_OF_SCOPE, Action.ESCALATE, Action.TECHNICAL_ERROR}:
        allow_mail = action == Action.ESCALATE and decision.material_gap
        return action, [], allow_mail
    if action == Action.FIND_DOCUMENT:
        return (action if evidence else Action.PARTIAL), evidence, False
    reliable = [source for source in evidence if source.location["reliable"]]
    if DURATION_QUESTION.search(situation.question):
        timed = [source for source in reliable if DURATION_EVIDENCE.search(source.text)]
        if (
            reliable
            and not timed
            and action in {Action.ANSWER, Action.MULTI_CONTEXT, Action.PARTIAL}
        ):
            return Action.ESCALATE, [], True
        reliable = timed
    scopes = {source.department for source in reliable if source.department}
    requested = set(situation.context.get("departments", []))
    if (
        scopes
        and not requested
        and len(result.departments) > 1
        and not situation.context.get("department_unknown")
        and situation.clarification_count < MAX_CLARIFICATIONS
    ):
        return Action.CLARIFY, [], False
    if action == Action.CONFLICT:
        if len(scopes) > 1 and (not requested or requested <= scopes):
            return Action.MULTI_CONTEXT, reliable, False
        grounded = len(reliable) >= 2 and len(scopes) <= 1
        return (action, reliable, True) if grounded else (Action.PARTIAL, [], False)
    if action == Action.PARTIAL:
        if not reliable and decision.material_gap:
            return Action.ESCALATE, [], True
        if len(requested) > 1 and PERMISSION_QUESTION.search(situation.question):
            scoped_rules = {
                source.department for source in reliable if PERMISSION_EVIDENCE.search(source.text)
            }
            if requested <= scoped_rules:
                return Action.MULTI_CONTEXT, reliable, False
        return action, reliable, decision.material_gap
    if not reliable:
        return Action.PARTIAL, [], False
    if len(requested) > 1 and not requested <= scopes:
        return Action.PARTIAL, reliable, False
    if len(scopes) > 1 or len(requested) > 1:
        return Action.MULTI_CONTEXT, reliable, False
    if action == Action.MULTI_CONTEXT:
        return Action.PARTIAL, reliable, False
    if scopes and not requested and len(result.departments) > 1:
        return Action.PARTIAL, reliable, False
    return action, reliable, False


class ConversationChanged(RuntimeError):
    pass


class Agent:
    def __init__(self, engine: Engine, settings: Settings, retriever: Retriever, llama: Llama):
        self.engine, self.settings = engine, settings
        self.retriever, self.llama = retriever, llama

    async def respond(self, session_id: str, user: dict, request: MessageInput) -> dict:
        def load_session():
            with self.engine.connect() as connection:
                session = (
                    connection.execute(
                        select(sessions).where(
                            sessions.c.id == session_id,
                            sessions.c.user_id == user["id"],
                        )
                    )
                    .mappings()
                    .one_or_none()
                )
                history = []
                if session and request.mode != "question" and session.state:
                    rows = connection.execute(
                        select(messages.c.role, messages.c.content)
                        .where(messages.c.session_id == session_id)
                        .order_by(messages.c.id.desc())
                        .limit(8)
                    ).all()
                    for row in reversed(rows):
                        if row.content.get("action") == "TECHNICAL_ERROR":
                            continue
                        clarification_data = row.content.get("clarification") or {}
                        text = clarification_data.get("question") or row.content["text"]
                        citations = [
                            source.get("text", "")[:180]
                            for source in row.content.get("sources", [])[:2]
                        ]
                        history.append(
                            {"role": row.role, "text": "\n".join([text[:450], *citations]).strip()}
                        )
                return session, history

        session, history = await to_thread(load_session)
        if session is None:
            raise LookupError("SESSION_NOT_FOUND")
        previous = session.state
        mode = request.mode
        if mode == "auto":
            mode = (
                "clarification"
                if previous.get("pending")
                else "followup"
                if previous
                else "question"
            )
        situation = Situation(request.text)
        if mode != "question":
            if not previous or (mode == "clarification" and not previous.get("pending")):
                raise ValueError("NO_PENDING_QUESTION")
            situation = Situation(**previous)
            if mode == "followup":
                if situation.pending:
                    raise ValueError("CLARIFICATION_PENDING")
                situation = Situation(request.text, context=situation.context)
        query = situation.question
        if history:
            earlier_questions = [
                item["text"][:220]
                for item in history
                if item["role"] == "user" and item["text"] != query
            ][-3:]
            query = "\n".join([query, *reversed(earlier_questions)])
        language = english(situation.question)
        result = None
        action, sources, should_escalate = Action.TECHNICAL_ERROR, [], False
        extra: dict = {}
        try:
            if mode == "clarification" or request.departments:
                initial = await to_thread(self.retriever.search, situation.question, {})
                if mode == "clarification" and not accept_clarification(
                    situation,
                    request.text,
                    initial.departments,
                ):
                    raise ValueError("INVALID_CLARIFICATION")
                if request.departments:
                    confirmed = known_departments(request.departments, initial.departments)
                    if len(confirmed) != len(request.departments):
                        raise ValueError("UNKNOWN_DEPARTMENT")
                    situation.context["departments"] = confirmed
            result = await to_thread(self.retriever.search, query, situation.context)
            if result.regulations < 1:
                extra["error"] = "CORPUS_UNAVAILABLE"
            else:
                remaining = MAX_CLARIFICATIONS - situation.clarification_count
                decision, supplied = await self.llama.decide(
                    situation.question,
                    situation.context,
                    result.sources,
                    remaining,
                    history=history,
                )
                action, sources, should_escalate = validate(decision, supplied, situation, result)
                if (
                    action == Action.PARTIAL
                    and len(sources) == 1
                    and not should_escalate
                    and not result.incomplete
                ):
                    try:
                        checked, supplied = await self.llama.decide(
                            situation.question,
                            situation.context,
                            result.sources,
                            remaining,
                            verify="answer",
                            history=history,
                        )
                    except LLMError as error:
                        extra["verification_error"] = error.args[0]
                    else:
                        check_action, check_sources, _approved = validate(
                            checked,
                            supplied,
                            situation,
                            result,
                        )
                        if check_action == Action.ANSWER:
                            action, sources = check_action, check_sources
                if (
                    should_escalate or (action == Action.PARTIAL and not sources)
                ) and not result.incomplete:
                    checked, supplied = await self.llama.decide(
                        situation.question,
                        situation.context,
                        result.sources,
                        remaining,
                        verify=True,
                        history=history,
                    )
                    check_action, check_sources, approved = validate(
                        checked, supplied, situation, result
                    )
                    empty_duration_check = (
                        action == Action.ESCALATE
                        and should_escalate
                        and decision.evidence
                        and DURATION_QUESTION.search(situation.question)
                        and check_action == Action.PARTIAL
                        and not check_sources
                    )
                    if not empty_duration_check:
                        action, sources = check_action, check_sources
                        should_escalate = approved and (should_escalate or not sources)
                        decision = checked
                if action == Action.CLARIFY:
                    key = decision.field or "department"
                    situation.pending = key
                    situation.clarification_count += 1
                    extra["clarification"] = clarification(key, result.departments, language)
        except (LLMError, EmbeddingError) as error:
            action, sources, should_escalate = Action.TECHNICAL_ERROR, [], False
            extra["error"] = error.args[0]

        if action == Action.TECHNICAL_ERROR and previous:
            situation = Situation(**previous)
        elif action != Action.CLARIFY:
            situation.pending = None

        def save() -> dict:
            with write(self.engine) as connection:
                saved = connection.execute(
                    sessions.update()
                    .where(
                        sessions.c.id == session_id,
                        sessions.c.user_id == user["id"],
                        sessions.c.revision == session.revision,
                    )
                    .values(state=asdict(situation), revision=sessions.c.revision + 1)
                )
                if saved.rowcount != 1 or (result and revision(connection) != result.revision):
                    raise ConversationChanged
                _, incomplete = corpus_info(connection)
                if should_escalate and not incomplete:
                    extra["ticket_id"] = enqueue(
                        connection,
                        self.settings,
                        session_id,
                        user,
                        situation.id,
                        situation.question,
                        situation.context,
                        result,
                    )
                status = NOTES.get(action, NOTES["NO_EVIDENCE"])[language]
                if extra.get("error") in {"CORPUS_UNAVAILABLE", "LLM_DISABLED"}:
                    status = NOTES[extra["error"]][language]
                if action == Action.PARTIAL and not sources:
                    status = NOTES["NO_EVIDENCE"][language]
                answer = {
                    "action": action.value,
                    "text": status,
                    "sources": [
                        source.public(include_text=action != Action.FIND_DOCUMENT)
                        for source in sources
                    ],
                    "notices": [
                        NOTES[code][language]
                        for code, enabled in (
                            ("STALE", incomplete),
                            ("OCR", any(source.location["method"] == "ocr" for source in sources)),
                        )
                        if enabled
                    ],
                    **extra,
                }
                connection.execute(
                    messages.insert().values(
                        session_id=session_id,
                        role="user",
                        content={"text": request.text},
                    )
                )
                answer_id = connection.execute(
                    messages.insert()
                    .values(
                        session_id=session_id,
                        role="assistant",
                        content=answer,
                    )
                    .returning(messages.c.id)
                ).scalar_one()
            return {"id": answer_id, **answer}

        return await to_thread(save)
