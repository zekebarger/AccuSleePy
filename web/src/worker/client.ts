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

  /** @throws an error with a message for the user, if the task fails */
  run<Name extends TaskName>(
    name: Name,
    input: Tasks[Name]['input'],
    onProgress: (fraction: number) => void = () => {},
  ): Promise<Tasks[Name]['output']> {
    const id = this.#nTasks++
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject, onProgress })
      this.#worker.postMessage({ type: 'task', id, name, input } satisfies WorkerRequest)
    })
  }
}
