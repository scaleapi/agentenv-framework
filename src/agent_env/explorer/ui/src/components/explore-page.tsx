import { useState } from 'react';
import Link from 'next/link';
import { SearchBox, pageBody } from './shared';
import { TasksHubPage } from './tasks-hub-page';
import { UniversesPage } from './universes-page';
import { WorkflowsPage } from './workflows-page';

export function ExplorePage({
  tab = 'universes',
  onSelectUniverse,
  onSelectTask,
}: {
  tab?: 'universes' | 'tasks' | 'workflows';
  onSelectUniverse: (id: string, version?: number) => void;
  onSelectTask: (id: string) => void;
}) {
  const [search, setSearch] = useState('');
  return (
    <div className={pageBody}>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 pb-3">
        <nav aria-label="Explore" className="flex gap-1">
          {(['universes', 'tasks', 'workflows'] as const).map(key => (
            <Link
              shallow
              key={key}
              href={`/${key}`}
              aria-current={tab === key ? 'page' : undefined}
              className={`rounded-md px-3 py-1.5 ${tab === key ? 'bg-neutral-100 font-medium' : 'text-neutral-600 hover:bg-neutral-50'}`}
            >
              {key.charAt(0).toUpperCase() + key.slice(1)}
            </Link>
          ))}
        </nav>
        <SearchBox label={`Search ${tab}`} value={search} onChange={setSearch} />
      </div>
      {tab === 'universes' && (
        <UniversesPage embedded externalSearch={search} onSelectUniverse={onSelectUniverse} />
      )}
      {tab === 'tasks' && <TasksHubPage embedded externalSearch={search} onSelectTask={onSelectTask} />}
      {tab === 'workflows' && <WorkflowsPage embedded externalSearch={search} />}
    </div>
  );
}
