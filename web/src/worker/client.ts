// Lets the interface wait for the worker to finish a task
import type { TaskName, Tasks, WorkerMessage, WorkerRequest } from './protocol'

interface PendingTask {
  resolve: (output: never) => void
  reject: (error: Error) => void
  onProgress: (fraction: number) => void
}

export class TaskRunner {
  readonly #worker: Worker
  readonly #pending = new Map<number, PendingTask>()
  #nTasks = 0

  constructor(worker: Worker) {
    this.#worker = worker
    worker.addEventListener('message', ({ data }: MessageEvent<WorkerMessage>) => {
      if (!('id' in data)) return
      const task = this.#pending.get(data.id)
      if (data.type === 'task-progress') {
        task?.onProgress(data.fraction)
        return
      }
      this.#pending.delete(data.id)
      if (data.type === 'task-done') task?.resolve(data.output as never)
      else task?.reject(new Error(data.message))
    })
  }

  /**
   * @param signal cancels the task. Only the ones related to training will actually stop early.
   * @throws an error with a message for the user if the task fails, or the signal's reason if
   *   it was canceled
   */
  run<Name extends TaskName>(
    name: Name,
    input: Tasks[Name]['input'],
    onProgress: (fraction: number) => void = () => {},
    signal?: AbortSignal,
  ): Promise<Tasks[Name]['output']> {
    const id = this.#nTasks++
    return new Promise((resolve, reject) => {
      signal?.throwIfAborted()
      signal?.addEventListener('abort', () => {
        // ignore anything else that happens
        if (!this.#pending.delete(id)) return
        this.#worker.postMessage({ type: 'cancel-task', id } satisfies WorkerRequest)
        reject(signal.reason)
      })
      this.#pending.set(id, { resolve, reject, onProgress })
      this.#worker.postMessage({ type: 'task', id, name, input } satisfies WorkerRequest)
    })
  }
}
