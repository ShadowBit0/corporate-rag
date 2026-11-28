from app.llm import Action, Decision
from tests.conftest import QUESTION, REGULATION, ask, session


def test_auto_context_is_scoped_to_the_selected_session(stack):
    client, _, model, browser, _, _, _ = stack
    active = session(client, browser)
    other = session(client, browser)
    assert ask(client, browser, active, QUESTION, mode="auto")["action"] == "ANSWER"
    assert model.histories[-1] == []

    model.override = Decision(
        action=Action.OUT_OF_SCOPE, evidence=[], field=None, material_gap=False, answer=[]
    )
    new_question = "А что было в предыдущем ответе?"
    ask(client, browser, active, new_question, mode="auto")
    assert model.calls[-1][0] == new_question
    history = model.histories[-1]
    assert history[0] == {"role": "user", "text": QUESTION}
    assert history[1]["role"] == "assistant" and REGULATION in history[1]["text"]
    ask(client, browser, other, "Первый вопрос другого диалога", mode="auto")
    assert model.histories[-1] == []


def test_auto_resolves_pending_clarification_and_retains_confirmed_context(stack):
    client, _, model, browser, _, _, _ = stack
    active = session(client, browser)
    question = "Как регистрировать заявку?"
    assert ask(client, browser, active, question, mode="auto")["action"] == "CLARIFY"
    choice = "Не знаю"
    assert ask(client, browser, active, choice, mode="auto")["action"] == "MULTI_CONTEXT"
    assert model.calls[-1][0] == question
    assert model.calls[-1][1]["department_unknown"]

    model.override = Decision(
        action=Action.OUT_OF_SCOPE, evidence=[], field=None, material_gap=False, answer=[]
    )
    followup = "Что будет дальше?"
    ask(client, browser, active, followup, mode="auto")
    assert model.calls[-1][0] == followup
    assert model.calls[-1][1]["department_unknown"]
    assert any(message["text"] == choice for message in model.histories[-1])
