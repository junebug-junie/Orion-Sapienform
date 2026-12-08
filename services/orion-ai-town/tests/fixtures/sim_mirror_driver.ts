// Driver for tests/test_sim_mirror.py — locks digest/weather snapshot join keys
// without Convex (Orion PR #4562 r3 Q1/Q4).
import {
  mirrorKindMismatch,
  mirrorSnapshotLookupKey,
} from './mirror_keys.ts';

const out: Record<string, unknown> = {};

// Digest: retain snapshotId = sha256(digest:<item_id>); sourceRefId is item_id.
{
  const itemId = 'news-42';
  const snapshotId =
    '087c12e12d5ad7404e611efc654857500823b358e09c252db9a13adf80ffc994';
  const key = mirrorSnapshotLookupKey({
    sourceRefId: itemId,
    correlationId: snapshotId,
  });
  out.digest_join = {
    key,
    uses_snapshot_not_item: key === snapshotId && key !== itemId,
    // Old bug: preferring sourceRefId looked up news-42 against the sha256 index.
    old_prefer_source_ref: String(itemId || snapshotId) === itemId,
  };
}

// Weather: sourceRefId == correlationId == snapshotId by construction.
{
  const sid = 'weather-hash-abc';
  out.weather_join = {
    key: mirrorSnapshotLookupKey({ sourceRefId: sid, correlationId: sid }),
    equal: true,
  };
}

// Prefer correlationId when both differ (digest shape).
out.prefers_correlation = mirrorSnapshotLookupKey({
  sourceRefId: 'external-id',
  correlationId: 'snap-hash',
}) === 'snap-hash';

out.empty_key = mirrorSnapshotLookupKey({}) === '';

out.kind_ok = mirrorKindMismatch('digest', 'digest') === null;
out.kind_mismatch = mirrorKindMismatch('weather', 'digest');
out.kind_missing_expected = mirrorKindMismatch('digest', undefined) === null;
out.kind_missing_snap = mirrorKindMismatch(undefined, 'digest');

console.log(JSON.stringify(out));
