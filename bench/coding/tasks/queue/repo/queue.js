/**
 * A job queue with a concurrency limit.
 *
 * add(fn, options) returns a promise for the job's result. Options:
 *   priority  higher runs first; equal priorities run in the order they were added,
 *             and a retry goes behind the waiting jobs of its priority (default 0)
 *   retries   how many times to try again after a failure (default 0)
 *   backoff   ms to wait before a retry, doubled each time (default 0). The job does
 *             not take up a slot while it waits
 *   timeout   ms allowed for each attempt (default none). A timeout counts as a failure. The
 *             attempt's signal is aborted, and its slot is free at once
 *   signal    an AbortSignal. Aborting rejects the promise with signal.reason at
 *             once, whether the job is waiting, backing off or running. A job that has not
 *             started never runs, and there are no more retries
 *
 * fn is called with { signal, attempt }: a signal that is aborted on timeout and when the
 * caller aborts, and the attempt number from 1. fn may also return a plain value or throw.
 *
 * pause() stops new attempts from starting; resume() continues. The queue keeps no listener on
 * a caller's signal after the job has settled.
 *
 * drain() resolves when every job added so far or in the meantime has settled, also when
 * jobs failed, and at once if there are none. Backing off counts as not settled.
 *
 * size is the number of jobs waiting for a slot; running is the number of slots in use.
 */
export class Queue {
  constructor({ concurrency = 1 } = {}) {
    if (!Number.isInteger(concurrency) || concurrency < 1) throw new RangeError("concurrency must be a positive integer");
    this.concurrency = concurrency;
    this.waiting = [];
    this.running = 0;
    this.paused = false;
    this.drainers = [];
  }

  get size() {
    return this.waiting.length;
  }

  add(fn, { priority = 0, retries = 0, backoff = 0, timeout, signal } = {}) {
    return new Promise((resolve, reject) => {
      const job = { fn, priority, retries, backoff, timeout, signal, attempt: 0, resolve, reject };
      if (signal) {
        signal.addEventListener("abort", () => {
          this.waiting.splice(this.waiting.indexOf(job), 1);
          reject(signal.reason);
        });
      }
      this.enqueue(job);
      this.next();
    });
  }

  enqueue(job) {
    const at = this.waiting.findIndex((other) => other.priority <= job.priority);
    if (at < 0) this.waiting.push(job);
    else this.waiting.splice(at, 0, job);
  }

  async next() {
    if (this.paused || this.running >= this.concurrency || !this.waiting.length) return;
    const job = this.waiting.shift();
    await null;
    this.running++;
    job.attempt++;
    try {
      const result = await this.attempt(job);
      job.resolve(result);
    } catch (error) {
      if (job.attempt <= job.retries) {
        setTimeout(() => this.enqueue(job), job.backoff * 2 ** job.attempt);
      } else {
        job.reject(error);
      }
    }
    this.running--;
    this.next();
    if (!this.waiting.length) this.drainers.forEach((resolve) => resolve());
  }

  attempt(job) {
    const controller = new AbortController();
    const work = job.fn({ signal: controller.signal, attempt: job.attempt });
    if (!job.timeout) return work;
    return Promise.race([
      work,
      new Promise((_, reject) => {
        setTimeout(() => {
          const error = new Error(`Timed out after ${job.timeout} ms`);
          controller.abort(error);
          reject(error);
        }, job.timeout);
      }),
    ]);
  }

  pause() {
    this.paused = true;
  }

  resume() {
    this.paused = false;
    this.next();
  }

  drain() {
    return new Promise((resolve) => this.drainers.push(resolve));
  }
}
