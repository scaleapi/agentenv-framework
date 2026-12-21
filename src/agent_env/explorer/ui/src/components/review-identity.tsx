import { Popover } from '@radix-ui/themes';
import type { Me } from '../lib/review-api';

/** Who the explorer says the person reading is, as `GET /api/v1/me` names them. */
export function IdentityBadge({ me }: { me: Me | null }) {
  if (!me) return null;
  return (
    <Popover.Root>
      <Popover.Trigger>
        <button
          data-identity={me.id}
          className="max-w-[24vw] truncate rounded px-2 py-1 text-xs text-neutral-600 hover:bg-neutral-100"
        >
          {me.id}
        </button>
      </Popover.Trigger>
      <Popover.Content align="end" size="1">
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-xs">
          <dt className="text-neutral-500">Account</dt>
          <dd>{me.id}</dd>
          <dt className="text-neutral-500">Tenant</dt>
          <dd>{me.tenant}</dd>
          <dt className="text-neutral-500">Groups</dt>
          <dd>{me.groups.join(', ') || 'None'}</dd>
        </dl>
      </Popover.Content>
    </Popover.Root>
  );
}

/** What a page shows when a route answered 401: the explorer doesn't know who the browser is. */
export function SignedOut({ what }: { what: string }) {
  return (
    <div
      role="alert"
      className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm flex flex-col gap-1"
      data-review-status="signed_out"
    >
      <p className="font-medium text-amber-900">You are signed out</p>
      <p className="text-amber-900/80">
        This explorer does not know who you are, so it shows no {what}. Sign in to it, then reload this page.
      </p>
    </div>
  );
}
