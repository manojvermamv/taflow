/// Fast, fixed-capacity circular ring buffer with zero allocations on updates.
#[derive(Debug, Clone)]
pub struct RingBuffer<T> {
    buf: Vec<T>,
    capacity: usize,
    head: usize,
    len: usize,
}

impl<T: Copy + Default> RingBuffer<T> {
    /// Creates an empty buffer holding at most `capacity` items.
    ///
    /// # Panics
    /// If `capacity` is 0.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "Capacity must be > 0");
        Self {
            buf: vec![T::default(); capacity],
            capacity,
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.len == self.capacity
    }

    /// Pushes a new item into the ring buffer, returning the evicted item if full.
    #[inline]
    pub fn push(&mut self, item: T) -> Option<T> {
        if self.len < self.capacity {
            let idx = (self.head + self.len) % self.capacity;
            self.buf[idx] = item;
            self.len += 1;
            None
        } else {
            let evicted = self.buf[self.head];
            self.buf[self.head] = item;
            self.head = (self.head + 1) % self.capacity;
            Some(evicted)
        }
    }

    /// Gets the most recent item (newest).
    #[inline]
    pub fn latest(&self) -> Option<T> {
        if self.len == 0 {
            None
        } else {
            let idx = (self.head + self.len - 1) % self.capacity;
            Some(self.buf[idx])
        }
    }

    /// Gets the oldest item in the window.
    #[inline]
    pub fn oldest(&self) -> Option<T> {
        if self.len == 0 {
            None
        } else {
            Some(self.buf[self.head])
        }
    }

    /// Gets item at index counting back from latest (0 = latest, 1 = 1 bar ago, etc.).
    #[inline]
    pub fn get_back(&self, index: usize) -> Option<T> {
        if index >= self.len {
            None
        } else {
            let idx = (self.head + self.len - 1 + self.capacity - (index % self.capacity)) % self.capacity;
            Some(self.buf[idx])
        }
    }

    /// Resets the buffer.
    #[inline]
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Iterator over elements in chronological order (oldest to newest).
    pub fn iter(&self) -> impl Iterator<Item = T> + '_ {
        (0..self.len).map(move |i| {
            let idx = (self.head + i) % self.capacity;
            self.buf[idx]
        })
    }
}

impl RingBuffer<f64> {
    #[inline]
    pub fn sum(&self) -> f64 {
        self.iter().sum()
    }

    #[inline]
    pub fn mean(&self) -> f64 {
        if self.len == 0 {
            0.0
        } else {
            self.sum() / self.len as f64
        }
    }

    #[inline]
    pub fn min(&self) -> f64 {
        self.iter().fold(f64::INFINITY, f64::min)
    }

    #[inline]
    pub fn max(&self) -> f64 {
        self.iter().fold(f64::NEG_INFINITY, f64::max)
    }
}

impl<T: Copy + Default> std::ops::Index<usize> for RingBuffer<T> {
    type Output = T;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.len, "RingBuffer index {index} out of range (len {})", self.len);
        let idx = (self.head + self.len - 1 + self.capacity - (index % self.capacity)) % self.capacity;
        &self.buf[idx]
    }
}

