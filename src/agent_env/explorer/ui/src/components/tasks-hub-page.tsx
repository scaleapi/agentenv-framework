import { Catalog, CopyChip, EntityLink, UniverseLink, pill } from './shared';
import {
  displayTaskName,
  firstText,
  isInternalTask,
  record,
  taskPrompt,
  taskSource,
  taskVerifier,
} from '../lib/display-name';

export function TasksHubPage({
  onSelectTask,
  embedded,
  externalSearch,
}: {
  onSelectTask: (taskId: string) => void;
  embedded?: boolean;
  externalSearch?: string;
}) {
  return (
    <Catalog
      endpoint="tasks"
      title="Tasks"
      nameOf={displayTaskName}
      isInternal={isInternalTask}
      embedded={embedded}
      externalSearch={externalSearch}
    >
      {item => {
        const id = String(item.id);
        const count = Array.isArray(item.steps) ? item.steps.length : 0;
        const source = taskSource(item);
        const verifier = taskVerifier(item);
        const name = displayTaskName(item);
        const description = firstText(record(item.metadata).description, item.description, taskPrompt(item));
        return (
          <article
            key={id}
            className="relative flex min-w-0 flex-col gap-2 rounded-lg border border-neutral-200 p-4 hover:bg-neutral-50"
          >
            <div className="flex items-start gap-2">
              <EntityLink
                page="task-detail"
                entityId={id}
                onNavigate={() => onSelectTask(id)}
                className="line-clamp-2 break-words text-sm font-medium after:absolute after:inset-0 hover:underline"
              >
                {name}
              </EntityLink>
              <span className={pill}>v{String(item.version)}</span>
            </div>
            {description && description !== name && (
              <p className="truncate text-xs text-neutral-600">{description}</p>
            )}
            <div className="flex flex-wrap items-center gap-2 text-xs text-neutral-600">
              {count} {count === 1 ? 'step' : 'steps'}
              {verifier && (
                <span className={pill} title={verifier}>
                  Verifier
                </span>
              )}
              {source && (
                <div className="relative min-w-0 max-w-full">
                  <UniverseLink source={source} />
                </div>
              )}
            </div>
            <div className="relative mt-auto self-start">
              <CopyChip id={id} />
            </div>
          </article>
        );
      }}
    </Catalog>
  );
}
