-- chat_turn picks against an equal draw, by who started the turn.
-- One rule for all three pick queries: closed reads only, no chat-stance reads, no readers that cannot choose (field_goals, projects, play).
WITH s AS (SELECT shown_id, reader_organ, event_ids, shown_at, cardinality(event_ids) k FROM experience_shown WHERE shown_at>now()-interval '30 days' AND cardinality(event_ids)>=2 AND reader_organ NOT IN ('field_goals','projects','play') AND closed_at IS NOT NULL AND coalesce(reader_run_ref,'') NOT LIKE 'thought_decision:%'),
i AS (SELECT s.shown_id, s.reader_organ, s.k, s.shown_at, x.ev, x.pos FROM s CROSS JOIN LATERAL unnest(s.event_ids) WITH ORDINALITY x(ev,pos)),
u AS (SELECT DISTINCT shown_id, event_id FROM experience_use WHERE coalesce(citing_ref,'') NOT LIKE '%|seed:%' AND coalesce(citing_ref,'') NOT LIKE '%|arc:%'),
j AS (SELECT i.*, (u.event_id IS NOT NULL)::int c FROM i LEFT JOIN u ON u.shown_id=i.shown_id AND u.event_id=i.ev),
e AS (SELECT j.*, sum(c) OVER (PARTITION BY shown_id)::numeric/k p FROM j) SELECT t.payload_json->>'speaker' sp, CASE WHEN e.reader_organ LIKE 'prime%' THEN 'prime' ELSE 'others' END r, sum(c) o, round(sum(p),1) x FROM e JOIN orion_scope.temporal_self_event t ON t.event_id=e.ev WHERE p>0 AND t.source_kind='chat_turn' GROUP BY 1,2 ORDER BY 1,2
