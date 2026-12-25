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
    this.pending = new Set();
  }

  get size() {
    return this.waiting.length;
  }

  add(fn, { priority = 0, retries = 0, backoff = 0, timeout, signal } = {}) {
    return new Promise((resolve, reject) => {
      if (signal?.aborted) return reject(signal.reason);
      const job = { fn, priority, retries, backoff, timeout, attempt: 0, done: false };
      this.pending.add(job);
      const abort = () => {
        const reason = signal.reason;
        const at = this.waiting.indexOf(job);
        if (at >= 0) this.waiting.splice(at, 1);
        clearTimeout(job.timer);
        job.settle(reject, reason);
        job.stop?.(reason);
      };
      job.settle = (how, value) => {
        if (job.done) return;
        job.done = true;
        signal?.removeEventListener("abort", abort);
        how(value);
        this.pending.delete(job);
        this.flush();
      };
      job.resolve = resolve;
      job.reject = reject;
      signal?.addEventListener("abort", abort);
      this.enqueue(job);
      this.next();
    });
  }
  flush() {
    if (this.pending.size) return;
    for (const resolve of this.drainers.splice(0)) resolve();
  }
  enqueue(job) {
    const at = this.waiting.findIndex((other) => other.priority < job.priority);
    if (at < 0) this.waiting.push(job);
    else this.waiting.splice(at, 0, job);
  }
  next() {
    while (!this.paused && this.running < this.concurrency && this.waiting.length) this.run(this.waiting.shift());
  }
  async run(job) {
    this.running++;
    job.attempt++;
    let failed = false, value;
    try { value = await this.attempt(job); } catch (error) { failed = true; value = error; }
    this.running--;
    if (!job.done) {
      if (!failed) job.settle(job.resolve, value);
      else if (job.attempt > job.retries) job.settle(job.reject, value);
      else job.timer = setTimeout(() => { this.enqueue(job); this.next(); }, job.backoff * 2 ** (job.attempt - 1));
    }
    this.next();
  }
  attempt(job) {
    const controller = new AbortController();
    let timer;
    return new Promise((resolve, reject) => {
      job.stop = (reason) => { controller.abort(reason); reject(reason); };
      if (job.timeout !== undefined) timer = setTimeout(() => job.stop(new Error(`Timed out after ${job.timeout} ms`)), job.timeout);
      Promise.resolve().then(() => { if (!controller.signal.aborted) return job.fn({ signal: controller.signal, attempt: job.attempt }); }).then(resolve, reject);
    }).finally(() => { clearTimeout(timer); job.stop = undefined; });
  }
  pause() {
    this.paused = true;
  }

  resume() {
    this.paused = false;
    this.next();
  }

  drain() {
    return new Promise((resolve) => { this.drainers.push(resolve); this.flush(); });
  }
}
