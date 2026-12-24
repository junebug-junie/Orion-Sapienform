-- Picks by third of the list (the list is ordered, so this is not the effect of position alone).
WITH s AS (SELECT shown_id, reader_organ, event_ids, shown_at, cardinality(event_ids) k FROM experience_shown WHERE shown_at>now()-interval '30 days' AND cardinality(event_ids)>=2 AND reader_organ<>'field_goals'),
i AS (SELECT s.shown_id, s.reader_organ, s.k, s.shown_at, x.ev, x.pos FROM s CROSS JOIN LATERAL unnest(s.event_ids) WITH ORDINALITY x(ev,pos)),
u AS (SELECT DISTINCT shown_id, event_id FROM experience_use WHERE coalesce(citing_ref,'') NOT LIKE '%|seed:%' AND coalesce(citing_ref,'') NOT LIKE '%|arc:%'),
j AS (SELECT i.*, (u.event_id IS NOT NULL)::int c FROM i LEFT JOIN u ON u.shown_id=i.shown_id AND u.event_id=i.ev),
e AS (SELECT j.*, sum(c) OVER (PARTITION BY shown_id)::numeric/k p FROM j) SELECT reader_organ, width_bucket((pos-0.5)/k,0,1,3) q, sum(c) obs, round(sum(p),1) exp FROM e WHERE p>0 GROUP BY 1,2 ORDER BY 1,2
