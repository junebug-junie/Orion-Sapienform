-- ORION-MIGRATION-REQUIRED-BY: none the shelf is read by the dig command from the library directory; no service boot queries these tables
-- Reference shelf (PR #4027). Documents Juniper chose. A row is not a memory.
-- Additive DDL plus a SELECT-only grant to orion_readonly: the post-pull auto-apply runs it.
-- The same grant also lives in scripts/sql/2026-12-07_grant_orion_readonly_reference_library.sql
-- (the blind gate reads grant files).

CREATE TABLE IF NOT EXISTS reference_document (
    document_id     text PRIMARY KEY,
    title           text NOT NULL,
    author          text NOT NULL,
    source_class    text NOT NULL,
    source_path     text NOT NULL,
    content_sha256  text NOT NULL,
    ingested_at     timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT reference_document_class_ck CHECK (
        source_class IN ('book', 'paper', 'article', 'technical_doc', 'note')
    ),
    CONSTRAINT reference_document_id_ck CHECK (document_id LIKE 'refdoc:%')
);

CREATE TABLE IF NOT EXISTS reference_passage (
    passage_id   text PRIMARY KEY,
    document_id  text NOT NULL REFERENCES reference_document (document_id),
    locator      text NOT NULL,
    text         text NOT NULL,
    ordinal      int NOT NULL,
    CONSTRAINT reference_passage_id_ck CHECK (passage_id LIKE 'refpsg:%')
);

CREATE INDEX IF NOT EXISTS idx_reference_passage_document ON reference_passage (document_id, ordinal);

CREATE TABLE IF NOT EXISTS reference_library_receipt (
    receipt_id   bigserial PRIMARY KEY,
    dig_id       text NOT NULL,
    kind         text NOT NULL,
    passage_id   text,
    document_id  text,
    query        text,
    score        double precision,
    use_kind     text,
    created_at   timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT reference_library_receipt_kind_ck CHECK (kind IN ('retrieved', 'opened', 'used')),
    CONSTRAINT reference_library_receipt_use_ck CHECK (
        (kind = 'used' AND use_kind IS NOT NULL) OR (kind <> 'used' AND use_kind IS NULL)
    )
);

GRANT SELECT ON public.reference_document, public.reference_passage, public.reference_library_receipt TO orion_readonly;
