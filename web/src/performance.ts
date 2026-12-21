/** Number of recent updates to include in the statistics */
const MAX_SAMPLES = 500

export interface UpdateStatistics {
  count: number
  /** time spent updating the plots, in milliseconds */
  drawMedian: number
  drawP95: number
  drawMax: number
  /** time from an event until the plots were updated, in milliseconds */
  latencyMedian: number
  latencyP95: number
}

function percentile(values: number[], fraction: number): number {
  if (values.length === 0) return 0
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.min(Math.floor(fraction * sorted.length), sorted.length - 1)]
}

/** Keeps track of how quickly the plots respond to user input. */
export class UpdateTimer {
  #draws: number[] = []
  #latencies: number[] = []

  record(eventTime: number, drawStart: number, drawEnd: number): void {
    this.#draws.push(drawEnd - drawStart)
    this.#latencies.push(drawEnd - eventTime)
    if (this.#draws.length > MAX_SAMPLES) {
      this.#draws.shift()
      this.#latencies.shift()
    }
  }

  reset(): void {
    this.#draws = []
    this.#latencies = []
  }

  get statistics(): UpdateStatistics {
    return {
      count: this.#draws.length,
      drawMedian: percentile(this.#draws, 0.5),
      drawP95: percentile(this.#draws, 0.95),
      drawMax: percentile(this.#draws, 1),
      latencyMedian: percentile(this.#latencies, 0.5),
      latencyP95: percentile(this.#latencies, 0.95),
    }
  }
}
