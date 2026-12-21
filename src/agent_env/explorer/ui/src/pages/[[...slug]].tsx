import { useEffect, useMemo, useState } from 'react';
import { useRouter } from 'next/router';
import Link from 'next/link';
import Image from 'next/image';
import { ChevronDown, ExternalLink } from 'lucide-react';
import { DropdownMenu } from '@radix-ui/themes';
import { type Page, pageToPath, FRAMEWORK_DOCS_URL } from '../components/shared';
import { ExplorePage } from '../components/explore-page';
import { EnvironmentsPage } from '../components/environments-page';
import { EnvDetailPage } from '../components/env-detail-page';
import { UniverseDetailPage } from '../components/universe-detail-page';
import { TaskDetailPage } from '../components/task-detail-page';
import { AgentsHubPage } from '../components/agents-hub-page';
import { AgentDetailPage } from '../components/agent-detail-page';
import { TaskRunnerPage } from '../components/task-runner-page';
import { DocsPage } from '../components/docs-page';
import { ReviewInboxPage } from '../components/review-inbox-page';
import { ReviewPage } from '../components/review-page';
import { IdentityBadge } from '../components/review-identity';
import { RunsPage, RunDetailPage } from '../components/runs-page';
import { createHttpReviewApi, reviewPath, type Me } from '../lib/review-api';
import { universePath } from '../lib/display-name';

const sections = new Map<string, [Page, Page]>([
  ['environments', ['environments', 'env-detail']],
  ['universes', ['universes', 'universe-detail']],
  ['tasks', ['tasks', 'task-detail']],
  ['workflows', ['workflows', 'workflows']],
  ['runs', ['runs', 'run-detail']],
  ['agents', ['agents', 'agent-detail']],
  ['task-runner', ['task-runner', 'task-runner']],
  ['docs', ['docs', 'docs']],
]);

function readRoute(url: string) {
  const { pathname, searchParams } = new URL(url, window.location.origin);
  const [section = '', id, step] = pathname.split('/').filter(Boolean);
  const pages = sections.get(section);
  const page: Page =
    section === 'reviews' ? (id && step ? 'review' : 'reviews') : (pages?.[id ? 1 : 0] ?? 'explore');
  const version = Number(searchParams.get('version'));
  return {
    page,
    entityId: id ? decodeURIComponent(id) : null,
    step: step ? decodeURIComponent(step) : null,
    selectedUniverseVersion: Number.isSafeInteger(version) && version > 0 ? version : undefined,
  };
}

const devPages = [
  ['environments', 'Environments'],
  ['agents', 'Agents'],
  ['task-runner', 'Task Runner'],
  ['docs', 'Docs'],
] as const;

export default function App() {
  const router = useRouter();
  const [route, setRoute] = useState<ReturnType<typeof readRoute> | null>(null);
  const [envHistory, setEnvHistory] = useState<string[]>([]);
  const [me, setMe] = useState<Me | null>(null);
  const [count, setCount] = useState(0);
  const api = useMemo(() => {
    const client = createHttpReviewApi();
    let identity: Promise<Me> | undefined;
    return {
      ...client,
      getMe: () =>
        (identity ??= client.getMe().catch(error => {
          identity = undefined;
          throw error;
        })),
    };
  }, []);
  useEffect(() => {
    const sync = (url: string) => {
      const next = readRoute(url);
      if (next.page !== 'env-detail') setEnvHistory([]);
      setRoute(next);
    };
    sync(window.location.href);
    router.events.on('routeChangeComplete', sync);
    return () => router.events.off('routeChangeComplete', sync);
  }, [router.events]);
  useEffect(() => {
    void api
      .getMe()
      .then(setMe)
      .catch(() => setMe(null));
  }, [api]);
  const page = route?.page;
  useEffect(() => {
    if (!page) return;
    let active = true;
    const update = async () => {
      try {
        const listed = await api.listReviews({ state: 'awaiting', limit: 1 });
        if (active) setCount(listed.total);
      } catch {
        if (active) setCount(0);
      }
    };
    void update();
    const timer = setInterval(update, 30000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [api, page]);

  const id = route?.entityId;
  const push = (url: string) => void router.push(url, undefined, { shallow: true });
  const navigateToUniverseDetail = (universeId: string, version?: number) =>
    push(universePath(universeId, version));
  const navigateToEnvDetail = (next: string) => {
    if (page === 'env-detail' && id) setEnvHistory(history => [...history, id]);
    push(pageToPath('env-detail', next));
  };
  const parent =
    page === 'review'
      ? 'reviews'
      : page === 'run-detail'
        ? 'runs'
        : page && ['tasks', 'task-detail', 'universes', 'universe-detail', 'workflows'].includes(page)
          ? 'explore'
          : page;
  return (
    <div className="flex h-screen flex-col overflow-hidden supports-[height:100dvh]:h-dvh">
      <header className="flex h-11 shrink-0 items-center gap-1 border-b border-neutral-200 bg-white px-2 text-sm sm:gap-4 sm:px-5">
        <Link
          shallow
          href="/"
          aria-label="AgentEnv"
          className="flex shrink-0 items-center gap-2 font-semibold"
        >
          <Image src="/logos/agentenv-icon.svg" alt="" width={20} height={20} priority />
          <span className="hidden sm:inline">AgentEnv</span>
        </Link>
        <nav className="flex h-full items-stretch gap-1" aria-label="Main">
          {(
            [
              ['explore', 'Explore'],
              ['runs', 'Runs'],
              ['reviews', 'Reviews'],
            ] as const
          ).map(([key, label]) => (
            <Link
              shallow
              href={pageToPath(key)}
              key={key}
              aria-current={parent === key ? 'page' : undefined}
              className={`flex items-center gap-1.5 border-b-2 px-1 sm:px-3 ${parent === key ? 'border-neutral-900 font-medium' : 'border-transparent text-neutral-600 hover:text-neutral-950'}`}
            >
              {label}
              {key === 'reviews' && count > 0 && (
                <span className="rounded-full bg-neutral-100 px-1.5 text-xs tabular-nums">{count}</span>
              )}
            </Link>
          ))}
        </nav>
        <div className="ml-auto flex min-w-0 items-center gap-1 sm:gap-3">
          <DropdownMenu.Root>
            <DropdownMenu.Trigger>
              <button className="inline-flex items-center gap-1 rounded px-1 py-1 text-xs text-neutral-600 hover:bg-neutral-100">
                Dev <ChevronDown size={12} />
              </button>
            </DropdownMenu.Trigger>
            <DropdownMenu.Content align="end" size="1">
              {devPages.map(([key, label]) => (
                <DropdownMenu.Item key={key} asChild>
                  <Link shallow href={pageToPath(key)}>
                    {label}
                  </Link>
                </DropdownMenu.Item>
              ))}
              <DropdownMenu.Separator />
              <DropdownMenu.Item asChild>
                <a href={FRAMEWORK_DOCS_URL} target="_blank" rel="noopener noreferrer">
                  Framework Docs <ExternalLink size={12} />
                </a>
              </DropdownMenu.Item>
            </DropdownMenu.Content>
          </DropdownMenu.Root>
          <IdentityBadge me={me} />
        </div>
      </header>
      <main key={page} className="min-h-0 flex-1 overflow-auto">
        {(page === 'explore' || page === 'universes' || page === 'tasks' || page === 'workflows') && (
          <ExplorePage
            tab={page === 'explore' ? 'universes' : page}
            onSelectUniverse={navigateToUniverseDetail}
            onSelectTask={task => push(pageToPath('task-detail', task))}
          />
        )}
        {page === 'universe-detail' && id && (
          <UniverseDetailPage
            key={id}
            universeId={id}
            initialVersion={route.selectedUniverseVersion}
            onVersionChange={version => navigateToUniverseDetail(id, version)}
            onBack={() => push('/universes')}
          />
        )}
        {page === 'task-detail' && id && (
          <TaskDetailPage key={id} taskId={id} onBack={() => push('/tasks')} />
        )}
        {page === 'runs' && <RunsPage />}
        {page === 'run-detail' && id && <RunDetailPage key={id} runRef={id} />}
        {page === 'reviews' && (
          <ReviewInboxPage
            api={api}
            onOpen={review => push(reviewPath(review.instance_id, review.step_id))}
          />
        )}
        {page === 'review' && id && route.step && (
          <ReviewPage
            key={reviewPath(id, route.step)}
            instanceId={id}
            stepId={route.step}
            onBack={() => push('/reviews')}
          />
        )}
        {page === 'environments' && <EnvironmentsPage onSelectEnv={navigateToEnvDetail} />}
        {page === 'env-detail' && id && (
          <EnvDetailPage
            envId={id}
            onNavigateToEnv={navigateToEnvDetail}
            onNavigateToUniverse={navigateToUniverseDetail}
            onBack={() => {
              const prev = envHistory.at(-1);
              setEnvHistory(history => history.slice(0, -1));
              push(pageToPath('env-detail', prev));
            }}
          />
        )}
        {page === 'agents' && (
          <AgentsHubPage onSelectAgent={agent => push(pageToPath('agent-detail', agent))} />
        )}
        {page === 'agent-detail' && id && <AgentDetailPage agentId={id} onBack={() => push('/agents')} />}
        {page === 'task-runner' && <TaskRunnerPage taskId={id ?? null} />}
        {page === 'docs' && <DocsPage />}
      </main>
    </div>
  );
}
