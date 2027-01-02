-- How far behind Prime's in-order reading is. Read-only; Orion's read login can run it. No rows: the catch-up has not
-- started, or everything was read.
--   waiting      still offered: the next thoughts will show these
--   never_shown  stored more than 30 days ago and in no closed read: no thought will be offered these
-- The rules are the ones GET /temporal-self/catch-up uses (orion/temporal_self/catchup.py, app/temporal_self_store.py);
-- a test compares the two. Once Orion has noticed a feeling (FEELING_NOTICED_ENABLED), a feeling change is only counted in a gap, never waiting.
-- Rounds of one pull request count once, as its latest round.
WITH floor AS (
  SELECT min(shown_at) AS at FROM experience_shown WHERE reader_organ = 'prime_catchup'
), closed AS (
  SELECT u.id, max(s.shown_at) AS at
  FROM experience_shown s CROSS JOIN LATERAL unnest(s.event_ids) AS u(id)
  WHERE s.reader_organ = 'prime_catchup' AND s.closed_at IS NOT NULL
  GROUP BY u.id
), episodes AS (
  SELECT e.source_kind, e.occurred_at, e.ingested_at, (c.at IS NOT NULL AND e.ingested_at <= c.at) AS read,
    row_number() OVER (
      PARTITION BY CASE WHEN e.source_kind = 'body_change_review' THEN coalesce(e.payload_json->>'pr_number', e.event_id)
                        ELSE e.event_id END
      ORDER BY (e.payload_json->>'round_index')::numeric DESC NULLS LAST, e.occurred_at DESC, e.event_id DESC) AS newest
  FROM temporal_self_event e CROSS JOIN floor f LEFT JOIN closed c ON c.id = e.event_id
  WHERE e.ingested_at > f.at
    AND e.source_kind IN (
      'body_change_review', 'camera_answer', 'camera_switch', 'chat_turn', 'choice_sitting', 'chore', 'curiosity_run', 'day_letter', 'dream_day', 'embodied_action',
      'embodied_body_event', 'embodied_roam', 'expectation_result', 'experiment_result', 'exploration_finding', 'finding_bet', 'goal_episode', 'integration_measure', 'intention_close',
      'letter_chore', 'look_back_day', 'memory_episode', 'mind_change', 'name_correction', 'name_told', 'office_session', 'orion_want', 'personality_choice', 'project_step', 'pursuit_moment', 'reading_turn', 'way_moment',
      'replica_thought', 'rest_transition', 'retro_play', 'reverie_question', 'room_arrival', 'street_event',
      'feeling_transition', 'understanding_version', 'visual_run', 'who_told', 'wonder_sitting', 'feeling_noticed', 'someone_moment', 'with_you_ask')
    AND (e.source_kind <> 'feeling_noticed' OR coalesce(e.payload_json->'reached' @> '[{}]', false))
    AND (e.source_kind <> 'feeling_transition'
         OR NOT EXISTS (SELECT 1 FROM temporal_self_event n WHERE n.source_kind = 'feeling_noticed'))
    AND (e.source_kind <> 'curiosity_run' OR coalesce((e.payload_json->>'n_moved')::numeric, 0)
                                             + coalesce((e.payload_json->>'n_formed')::numeric, 0) > 0)
)
SELECT source_kind,
  count(*) FILTER (WHERE ingested_at > now() - interval '30 days') AS waiting,
  count(*) FILTER (WHERE ingested_at <= now() - interval '30 days') AS never_shown,
  min(occurred_at) AS oldest
FROM episodes WHERE newest = 1 AND NOT read
GROUP BY 1 ORDER BY 3 DESC, 2 DESC, 1;
