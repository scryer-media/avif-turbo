//! The threads an encode runs on.

use rayon::{
    ThreadPool, ThreadPoolBuilder,
    iter::{IntoParallelIterator, ParallelIterator},
};

/// Where the work of one encode goes. None of these changes the bytes.
pub(super) enum Workers {
    /// All of it stays on the calling thread, without Rayon.
    Caller,
    /// The Rayon pool that the calling thread belongs to.
    Shared,
    /// A pool started for this encode, which ends with it.
    Own(ThreadPool),
}

impl Workers {
    /// Those for `threads` threads, and no more than there are `tiles`, those
    /// of the alpha included.
    pub fn new(threads: u16, tiles: usize) -> Self {
        let threads = usize::from(threads.clamp(1, 256)).min(tiles);
        if threads <= 1 || !crate::HAS_THREADS {
            return Self::Caller;
        }
        if rayon::current_thread_index().is_some() {
            return Self::Shared;
        }
        // Without the threads to help, the calling one does all of it.
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_or(Self::Caller, Self::Own)
    }

    /// Whether the encoder has to code its tiles one after the other.
    pub fn is_serial(&self) -> bool {
        matches!(self, Self::Caller)
    }

    /// The pool to use in place of the current one.
    pub fn pool(&self) -> Option<&ThreadPool> {
        match self {
            Self::Caller | Self::Shared => None,
            Self::Own(pool) => Some(pool),
        }
    }

    /// Does `work` where what it splits up reaches these threads.
    pub fn run<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        match self.pool() {
            Some(pool) => pool.install(work),
            None => work(),
        }
    }

    /// Both results, worked out at the same time where there are threads.
    pub fn join<A: Send, B: Send>(
        &self,
        a: impl FnOnce() -> A + Send,
        b: impl FnOnce() -> B + Send,
    ) -> (A, B) {
        if self.is_serial() {
            return (a(), b());
        }
        self.run(|| rayon::join(a, b))
    }

    /// `work` done to each of `items`, at the same time where there are
    /// threads. The results are in the order of the items.
    pub fn map<T: Send, R: Send, E: Send>(
        &self,
        items: Vec<T>,
        work: impl Fn(T) -> Result<R, E> + Sync + Send,
    ) -> Result<Vec<R>, E> {
        if self.is_serial() {
            return items.into_iter().map(work).collect();
        }
        self.run(|| items.into_par_iter().map(work).collect())
    }
}
