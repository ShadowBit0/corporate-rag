CREATE TABLE users (
    id TEXT NOT NULL,
    email TEXT NOT NULL,
    token_hash TEXT NOT NULL,
    admin BOOLEAN NOT NULL,
    PRIMARY KEY (id),
    UNIQUE (email),
    UNIQUE (token_hash)
);

CREATE TABLE sessions (
    id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    state JSON NOT NULL,
    revision INTEGER NOT NULL,
    created_at FLOAT NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(user_id) REFERENCES users (id)
);

CREATE TABLE messages (
    id INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content JSON NOT NULL,
    created_at FLOAT NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(session_id) REFERENCES sessions (id)
);

CREATE TABLE documents (
    id TEXT NOT NULL,
    title TEXT NOT NULL,
    department TEXT NOT NULL,
    origin_url TEXT NOT NULL,
    kind TEXT NOT NULL,
    active_version_id TEXT,
    deleted BOOLEAN NOT NULL,
    created_at FLOAT NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(active_version_id) REFERENCES document_versions (id)
);

CREATE TABLE document_versions (
    id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    blob TEXT NOT NULL,
    checksum TEXT NOT NULL,
    label TEXT NOT NULL,
    title TEXT NOT NULL,
    department TEXT NOT NULL,
    origin_url TEXT NOT NULL,
    created_at FLOAT NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(document_id) REFERENCES documents (id)
);

CREATE TABLE indexing_jobs (
    id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    lease_until FLOAT,
    lease_token TEXT,
    created_at FLOAT NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(version_id) REFERENCES document_versions (id)
);

CREATE TABLE chunks (
    id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    parent_id TEXT,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    location JSON NOT NULL,
    embedding BLOB,
    embedding_space TEXT,
    PRIMARY KEY (id),
    FOREIGN KEY(version_id) REFERENCES document_versions (id),
    FOREIGN KEY(parent_id) REFERENCES chunks (id)
);

CREATE TABLE index_revision (
    id INTEGER NOT NULL,
    revision INTEGER NOT NULL,
    PRIMARY KEY (id)
);

CREATE TABLE tickets (
    id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    situation_id TEXT NOT NULL,
    question TEXT NOT NULL,
    context JSON NOT NULL,
    source_versions JSON NOT NULL,
    index_revision INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at FLOAT NOT NULL,
    PRIMARY KEY (id),
    UNIQUE (session_id, situation_id),
    FOREIGN KEY(session_id) REFERENCES sessions (id),
    FOREIGN KEY(user_id) REFERENCES users (id)
);

CREATE TABLE email_outbox (
    id TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    sender TEXT NOT NULL,
    recipient TEXT NOT NULL,
    cc TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL,
    next_at FLOAT NOT NULL,
    error TEXT,
    PRIMARY KEY (id),
    UNIQUE (ticket_id),
    FOREIGN KEY(ticket_id) REFERENCES tickets (id),
    UNIQUE (message_id)
);

CREATE TABLE email_messages (
    id TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    sender TEXT NOT NULL,
    raw BLOB NOT NULL,
    created_at FLOAT NOT NULL,
    PRIMARY KEY (id),
    FOREIGN KEY(ticket_id) REFERENCES tickets (id),
    UNIQUE (message_id)
);

CREATE TABLE faq (
    id TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    context JSON NOT NULL,
    review_required BOOLEAN NOT NULL,
    created_at FLOAT NOT NULL,
    PRIMARY KEY (id),
    UNIQUE (ticket_id),
    FOREIGN KEY(ticket_id) REFERENCES tickets (id),
    FOREIGN KEY(message_id) REFERENCES email_messages (id),
    UNIQUE (document_id),
    FOREIGN KEY(document_id) REFERENCES documents (id)
);

CREATE TABLE faq_documents (
    faq_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    PRIMARY KEY (faq_id, version_id),
    FOREIGN KEY(faq_id) REFERENCES faq (id),
    FOREIGN KEY(version_id) REFERENCES document_versions (id)
);

CREATE INDEX ix_sessions_user_id ON sessions (user_id);

CREATE INDEX ix_messages_session_id ON messages (session_id);

CREATE INDEX ix_document_versions_document_id ON document_versions (document_id);

CREATE INDEX ix_indexing_jobs_version_id ON indexing_jobs (version_id);

CREATE INDEX ix_jobs_status_created ON indexing_jobs (status, created_at);

CREATE INDEX ix_chunks_parent_id ON chunks (parent_id);

CREATE INDEX ix_chunks_version_id ON chunks (version_id);

CREATE INDEX ix_tickets_session_id ON tickets (session_id);

CREATE INDEX ix_tickets_user_id ON tickets (user_id);

CREATE INDEX ix_outbox_status_next ON email_outbox (status, next_at);
