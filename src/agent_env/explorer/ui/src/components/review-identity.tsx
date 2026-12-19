import { User } from 'lucide-react';
import type { Me } from '../lib/review-api';

/** Who the explorer says the person reading is, as `GET /api/v1/me` names them. */
export function IdentityBadge({ me }: { me: Me | null }) {
  if (!me) return null;
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-[var(--muted-foreground)]" data-identity={me.id}>
      <User size={12} />
      signed in as <span className="font-mono text-[var(--foreground)]">{me.id}</span>
      {me.groups.length > 0 && <span>· groups {me.groups.join(', ')}</span>}
      {me.kind !== 'person' && <span>· {me.kind}</span>}
    </span>
  );
}

/** What a page shows when a route answered 401: the explorer doesn't know who the browser is. */
export function SignedOut({ what }: { what: string }) {
  return (
    <div role="alert" className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm flex flex-col gap-1" data-review-status="signed_out">
      <p className="font-medium text-amber-900">You are signed out</p>
      <p className="text-amber-900/80">
        This explorer does not know who you are, so it shows no {what}. Sign in to it, then reload this page.
      </p>
    </div>
  );
}
