CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    corpus text, document_id text, version int, chunk_id int,
    scope text, tenant_id text, title text, content text, kind text,
    embedding vector(384) NOT NULL,
    PRIMARY KEY(corpus, document_id, version, chunk_id)
);

CREATE TABLE IF NOT EXISTS memories (
    space text, owner text, name text, value text, version int, deleted boolean,
    modified timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY(space,owner,name)
);

CREATE TABLE IF NOT EXISTS memory_vectors (
    space text, owner text, name text, version int, embedding vector(384),
    PRIMARY KEY(space,owner,name)
);

CREATE TABLE IF NOT EXISTS requests (
    id uuid PRIMARY KEY, space text, owner text, session text, key text, payload jsonb,
    config text, state text, started timestamptz DEFAULT clock_timestamp(),
    answer text, trace jsonb, proposal jsonb, UNIQUE(space,owner,key)
);
CREATE UNIQUE INDEX IF NOT EXISTS active_dialog ON requests(space,owner,session) WHERE state='running';

CREATE TABLE IF NOT EXISTS messages (
    request_id uuid REFERENCES requests, role text, content text,
    PRIMARY KEY(request_id,role)
);

CREATE TABLE IF NOT EXISTS proposals (
    id uuid PRIMARY KEY, space text, owner text, session text, draft jsonb, state text, ticket jsonb
);
