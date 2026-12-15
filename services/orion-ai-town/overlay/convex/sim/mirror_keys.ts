// Pure mirror provenance helpers (living-world design §5 / A9).
// Kept free of Convex so Node drivers can lock the digest/weather join key.

export type MirrorKind = 'weather' | 'digest';

/**
 * Snapshot row key for inject. correlationId is always the retain snapshotId
 * for both digest (sha256 of digest:<item_id>) and weather (observation hash).
 * Digest sourceRefId is the external item_id and must not be used as snapshotId.
 */
export function mirrorSnapshotLookupKey(input: {
  sourceRefId?: string;
  correlationId?: string;
}): string {
  return String(input.correlationId || input.sourceRefId || '').trim();
}

/** Refuse when the retained row's kind does not match the inject claim. */
export function mirrorKindMismatch(
  snapKind: string | undefined | null,
  expectedKind: string | undefined | null,
): string | null {
  const want = String(expectedKind || '').trim();
  if (!want) return null;
  const have = String(snapKind || '').trim();
  if (!have) return 'mirror snapshot missing kind';
  if (have !== want) {
    return `mirror snapshot kind mismatch: have ${have}, want ${want}`;
  }
  return null;
}
