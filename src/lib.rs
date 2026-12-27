#![no_std]
#![cfg_attr(feature = "alloc", feature(alloc))]
#![cfg_attr(feature = "collections", feature(collections))]
#![cfg_attr(feature = "const_fn", feature(const_fn))]

//! See documentation for the [struct AtomicRingBuffer](struct.AtomicRingBuffer.html).

#[cfg(any(test, feature = "std"))]
#[macro_use]
extern crate std;
#[cfg(feature = "std")]
use std::boxed::Box;
#[cfg(feature = "std")]
use std::vec::Vec;

#[cfg(all(not(feature = "std"), feature = "alloc"))]
extern crate alloc;
#[cfg(all(not(feature = "std"), feature = "alloc"))]
use alloc::boxed::Box;

#[cfg(all(not(feature = "std"), feature = "collections"))]
extern crate collections;
#[cfg(all(not(feature = "std"), feature = "collections"))]
use collections::vec::Vec;

use core::usize;
use core::sync::atomic::{AtomicUsize, Ordering};
use core::marker::PhantomData;
use core::cell::UnsafeCell;

/// A marker trait indicating that `as_mut()` and `as_ref()` always return
/// the same pointer.
///
/// When using `as_ref()` or `as_mut()`, it is generally reasonable to assume that:
///
///    * both return a pointer to the same data, and
///    * this pointer never changes.
///
/// These assumptions are vital when writing unsafe code.
///
/// However, it is legal (although likely counterproductive) to implement `as_ref()`
/// and `as_mut()` that violate this assumption, and when coupled with unsafe code
/// this results in breach of memory safety. Hence, this (unsafe to implement)
/// trait is used to indicate that the implementation is sane.
pub unsafe trait InvariantAsMut<T: ?Sized>: AsMut<T> + AsRef<T> {}

macro_rules! array_impl {
    () => ();
    ($n:expr) => (unsafe impl<T> InvariantAsMut<[T]> for [T; $n] {});
    ($n:expr, $( $r:expr ),*) => (array_impl!($n); array_impl!($( $r ),*););
}

unsafe impl<'a, T, U> InvariantAsMut<U> for &'a mut T
    where T: InvariantAsMut<U> + ?Sized, U: ?Sized {}

#[cfg(any(feature = "std", feature = "alloc"))]
unsafe impl<T: ?Sized> InvariantAsMut<T> for Box<T> {}

#[cfg(any(feature = "std", feature = "collections"))]
unsafe impl<T> InvariantAsMut<Vec<T>> for Vec<T> {}
#[cfg(any(feature = "std", feature = "collections"))]
unsafe impl<T> InvariantAsMut<[T]> for Vec<T> {}

unsafe impl<T> InvariantAsMut<[T]> for [T] {}

array_impl!(0,  1,  2,  3,   4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);

/// The errors that may happen during an enqueue or a dequeue operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The ring buffer is full (during an enqueue operation) or empty
    /// (during a dequeue operation).
    Exhausted,
    /// Another operation of the same kind (enqueue or dequeue) is being performed.
    Locked
}

/// A fixed-size multi-producer multi-consumer queue that works on bare-metal systems.
///
/// An atomic ring buffer provides two basic operations: enqueue and dequeue, both acting
/// on a single element. Under certain restrictions, the queue is lock-free or wait-free.
///
/// Lock-freedom means that, when the whole program is run for sufficient time, at least
/// one thread of execution is making progress, although any individual thread may stall
/// indefinitely. This data structure is lock-free when every closure passed to `enqueue()`
/// or `dequeue()` terminates in a bounded time.
///
/// Wait-freedom means that any operation on the data structure terminates in a bounded time.
/// This data structure is wait-free with respect to a producer (consumer) when there is only
/// one producer (consumer).
///
/// # Modes of operation
///
/// This data structure provides different useful guarantees depending on how it's used.
/// It may be used as a locking multiple-producer multiple-consumer queue, lock-free
/// multiple-producer multiple-consumer queue, or a wait-free single-producer single-consumer
/// queue.
///
/// ## Locking queue
///
/// While the closure passed to `enqueue()` or `dequeue()` executes, there is a lock on
/// the producer or consumer side. No other thread of execution may enqueue or dequeue elements,
/// and the corresponding call will return `Err(Error::Locked)`.
///
/// Even when an operating system is present, the queue provides no functionality to suspend
/// and afterwards wake the current thread of execution. This can be added on top of the queue
/// using a building block such as [thread parking][park] or a [futex][].
///
/// [park]:  https://doc.rust-lang.org/nightly/std/thread/index.html#blocking-support-park-and-unpark
/// [futex]: https://en.wikipedia.org/wiki/Futex
///
/// ## Lock-free queue
///
/// It may seem odd to use locks for implementing a lock-free queue. However, when the lock
/// is always taken for a bounded amount of time, the lock-free property is preserved.
///
/// Defining the queue operations as passing a `&mut` pointer has several benefits: there is
/// no requirement for a `T: Copy` bound; exactly one copy will be performed; it is possible
/// to read or write only a part of the element.
///
/// Another benefit is implementation simplicity. This queue implementation uses contiguous
/// storage and two indexes to manage itself. In order to ensure atomic updates, a 'true'
/// lock-free implementation would have to use a linked list, which inflicts excessive overhead
/// for small elements (e.g. `u8`) and makes it impossible to initialize a `static` with
/// a new queue.
///
/// To aid the lock-free mode of operation, the `enqueue_spin()` and `dequeue_spin()` methods
/// can be used, which retry the operation every time one fails with an `Error::Locked`.
///
/// ## Wait-free queue
///
/// Lock-freedom is not always enough. In a real-time system, not only the entire program must
/// make progress, but also certain threads of execution must make progress quickly enough.
///
/// When there is only one producer (only one consumer), the enqueue (dequeue) operation is
/// guaranteed to terminate in bounded time, and never return `Err(Error::Locked)`.
/// If there is both only a single producer and a single consumer, the queue is fully wait-free.
///
/// A partially wait-free queue is still useful. For example, if only an interrupt handler bound
/// to a single core produces elements, but multiple threads consume them, the interrupt handler
/// is still guaranteed to terminate in bounded time.
///
/// # Panic safety
///
/// The queue maintains memory safety even if an enqueue or a dequeue operation panics.
/// However, it will remain locked forever.
pub struct AtomicRingBuffer<T, U: InvariantAsMut<[T]>> {
    phantom: PhantomData<T>,
    /// Reader pointer, modulo `storage.len() * 2`.
    /// The next dequeue operation will read from storage[reader].
    reader:  AtomicUsize,
    /// Writer pointer, modulo `storage.len() * 2`.
    /// The next enqueue operation will write to storage[writer].
    writer:  AtomicUsize,
    /// Underlying storage. Wrapped in an UnsafeCell, since a dequeue and an enqueue operation
    /// may return a &mut pointer to different parts of the storage.
    storage: UnsafeCell<U>
}

unsafe impl<T, U: InvariantAsMut<[T]>> Sync for AtomicRingBuffer<T, U> {}

// To avoid the need for a separate empty/non-empty flag (which couldn't really be integrated
// with usize atomic operations, since both the reader and the writer may need to set it),
// as well as to avoid losing one element of the buffer (which is fine if the element is an u8
// but less fine when it's a [u8; 1500] network packet buffer), we use a clever trick.
//
// Specifically, we treat both reader and writer pointers as modulo capacity when accessing
// the storage, but modulo capacity * 2 when advancing or comparing them. As such, if, say,
// we have the capacity 5, r=3 w=3 means an empty buffer, and r=3 w=8 means a full buffer.
//
// This is an improved variant of the technique presented in [JuhoSnellman][], which doesn't
// have the drawback of requiring power-of-2 buffers (which is not currently possible to enforce
// when using `const fn`).
//
// [JuhoSnellman]: https://www.snellman.net/blog/archive/2016-12-13-ring-buffers/.

/// An `usize` value with only the MSB set.
const LOCK_BIT: usize = (core::usize::MAX - 1) / 2 + 1;

#[inline]
fn wrap_index(pos: usize, capacity: usize) -> usize {
    if pos >= capacity { pos - capacity } else { pos }
}

#[inline]
fn enqueue_slot_and_full_reader(writer: usize, capacity: usize) -> (usize, usize) {
    if writer >= capacity {
        let wrapped = writer - capacity;
        (wrapped, wrapped)
    } else {
        (writer, writer + capacity)
    }
}

#[inline]
fn advance_pos(pos: usize, capacity: usize) -> usize {
    let next = pos + 1;
    if next == capacity * 2 { 0 } else { next }
}

impl<T, U: InvariantAsMut<[T]>> AtomicRingBuffer<T, U> {
    #[cfg(not(feature = "const_fn"))]
    /// Create a ring buffer.
    pub fn new(storage: U) -> AtomicRingBuffer<T, U> {
        AtomicRingBuffer {
            storage: UnsafeCell::new(storage),
            reader:  AtomicUsize::new(0),
            writer:  AtomicUsize::new(0),
            phantom: PhantomData
        }
    }

    #[cfg(feature = "const_fn")]
    /// Create a ring buffer.
    pub const fn new(storage: U) -> AtomicRingBuffer<T, U> {
        AtomicRingBuffer {
            storage: UnsafeCell::new(storage),
            reader:  AtomicUsize::new(0),
            writer:  AtomicUsize::new(0),
            phantom: PhantomData
        }
    }

    /// Enqueue an element.
    ///
    /// This function returns `Err(Error::Exhausted)` if the queue is full,
    /// or `Err(Error::Locked)` if another enqueue operation is in progress.
    #[inline]
    pub fn enqueue<F: FnOnce(&mut T) -> R, R>(&self, f: F) -> Result<R, Error> {
        let mut writer = self.writer.load(Ordering::Relaxed);
        loop {
            // If the writer pointer changes after this point, we'll detect it when doing CAS.
            if writer & LOCK_BIT != 0 {
                // Someone is already enqueueing an element.
                return Err(Error::Locked)
            }

            match self.writer.compare_exchange_weak(writer, writer | LOCK_BIT,
                                                    Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => {
                    // Someone else has enqueued an element, start over.
                    writer = actual;
                }
            }
        }

        let storage  = unsafe { (*self.storage.get()).as_ref() };
        let capacity = storage.len();

        let reader = self.reader.load(Ordering::Acquire);
        // If the reader pointer advances after this point, we may (wrongly) determine
        // that the queue is full, when it is not. This is conservative and fine.

        let (index, full_reader) = enqueue_slot_and_full_reader(writer, capacity);
        if full_reader == (reader & !LOCK_BIT) {
            // The queue is full. Release the lock with Release ordering to preserve the
            // happens-before chain from prior enqueues to future dequeues.
            self.writer.store(writer, Ordering::Release);
            return Err(Error::Exhausted)
        }

        // At this point, we have exclusive access over storage[writer].
        let ptr = unsafe { storage.as_ptr().offset(index as isize) };
        let result = f(unsafe { &mut *(ptr as *mut T) });

        // Advance the write index, and release the lock, in the same operation.
        let next_writer = advance_pos(writer, capacity);
        self.writer.store(next_writer, Ordering::Release);

        Ok(result)
    }

    /// Dequeue an element.
    ///
    /// This function returns `Err(Error::Exhausted)` if the queue is empty,
    /// or `Err(Error::Locked)` if another dequeue operation is in progress.
    #[inline]
    pub fn dequeue<F: FnOnce(&mut T) -> R, R>(&self, f: F) -> Result<R, Error> {
        let mut reader = self.reader.load(Ordering::Relaxed);
        loop {
            // If the reader pointer changes after this point, we'll detect it when doing CAS.
            if reader & LOCK_BIT != 0 {
                // Someone is already dequeueing an element.
                return Err(Error::Locked)
            }

            match self.reader.compare_exchange_weak(reader, reader | LOCK_BIT,
                                                    Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => {
                    // Someone else has dequeued an element, start over.
                    reader = actual;
                }
            }
        }

        let writer = self.writer.load(Ordering::Acquire);
        // If the writer pointer advances after this point, we may (wrongly) determine
        // that the queue is empty, when it is not. This is conservative and fine.

        if reader == (writer & !LOCK_BIT) {
            // The ring buffer is empty. Release the lock with Release ordering to preserve
            // the happens-before chain from prior dequeues to future enqueues.
            self.reader.store(reader, Ordering::Release);
            return Err(Error::Exhausted)
        }

        let storage  = unsafe { (*self.storage.get()).as_ref() };
        let capacity = storage.len();

        // At this point, we have exclusive access over storage[reader].
        let index = wrap_index(reader, capacity);
        let ptr = unsafe { storage.as_ptr().offset(index as isize) };
        let result = f(unsafe { &mut *(ptr as *mut T) });

        // Advance the read index, and release the lock, in the same operation.
        let next_reader = advance_pos(reader, capacity);
        self.reader.store(next_reader, Ordering::Release);

        Ok(result)
    }

    /// Enqueue an element.
    ///
    /// This function returns `Err(())` if the queue is full, and retries the operation
    /// if another enqueue operation is in progress.
    #[inline]
    pub fn enqueue_spin<F: FnMut(&mut T) -> R, R>(&self, mut f: F) -> Result<R, ()> {
        loop {
            match self.enqueue(&mut f) {
                Ok(result) => return Ok(result),
                Err(Error::Locked) => core::hint::spin_loop(),
                Err(Error::Exhausted) => return Err(())
            }
        }
    }

    /// Dequeue an element.
    ///
    /// This function returns `Err(())` if the queue is empty, and retries the operation
    /// if another dequeue operation is in progress.
    #[inline]
    pub fn dequeue_spin<F: FnMut(&mut T) -> R, R>(&self, mut f: F) -> Result<R, ()> {
        loop {
            match self.dequeue(&mut f) {
                Ok(result) => return Ok(result),
                Err(Error::Locked) => core::hint::spin_loop(),
                Err(Error::Exhausted) => return Err(())
            }
        }
    }
}

#[cfg(test)]
mod test {
    use std::vec::Vec;
    use std::thread;
    use std::sync::{Arc, Mutex};
    use super::*;

    #[cfg(feature = "const_fn")]
    static TEST_CONST_FN: AtomicRingBuffer<u8, [u8; 16]> = AtomicRingBuffer::new([0; 16]);

    #[test]
    fn test_single_elem() {
        let queue = AtomicRingBuffer::new([0u8; 1]);
        assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
        assert_eq!(queue.enqueue(|x| *x = 1), Ok(()));
        assert_eq!(queue.enqueue(|x| *x = 1), Err(Error::Exhausted));
        assert_eq!(queue.dequeue(|x| *x), Ok(1));
    }

    #[test]
    fn test_four_elems() {
        let queue = AtomicRingBuffer::new([0u8; 4]);
        assert_eq!(queue.enqueue(|x| *x = 1), Ok(()));
        assert_eq!(queue.enqueue(|x| *x = 2), Ok(()));
        assert_eq!(queue.enqueue(|x| *x = 3), Ok(()));
        assert_eq!(queue.enqueue(|x| *x = 4), Ok(()));
        assert_eq!(queue.enqueue(|x| *x = 5), Err(Error::Exhausted));
        assert_eq!(queue.dequeue(|x| *x), Ok(1));
        assert_eq!(queue.dequeue(|x| *x), Ok(2));
        assert_eq!(queue.enqueue(|x| *x = 5), Ok(()));
        assert_eq!(queue.enqueue(|x| *x = 6), Ok(()));
        assert_eq!(queue.dequeue(|x| *x), Ok(3));
        assert_eq!(queue.dequeue(|x| *x), Ok(4));
        assert_eq!(queue.dequeue(|x| *x), Ok(5));
        assert_eq!(queue.dequeue(|x| *x), Ok(6));
        assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
    }

    #[test]
    fn test_locking() {
        let queue = AtomicRingBuffer::new([0u8; 4]);
        // enqueue while enqueueing
        queue.enqueue(|_| {
            assert_eq!(queue.enqueue(|x| *x = 1), Err(Error::Locked));
        }).unwrap();
        // dequeue while dequeueing
        assert_eq!(queue.enqueue(|x| *x = 1), Ok(()));
        queue.dequeue(|_| {
            assert_eq!(queue.dequeue(|x| *x), Err(Error::Locked));
        }).unwrap();
    }

    const BUF_SIZE: usize = 10;
    const COUNT_TO: usize = 1_000_000;

    #[test]
    fn test_stress_mpsc() {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Elem {
            X,
            A(usize),
            B(usize)
        }

        let queue = Arc::new(AtomicRingBuffer::new([Elem::X; BUF_SIZE]));

        macro_rules! producer {
            ($queue:ident, $kind:ident) => ({
                let queue = $queue.clone();
                thread::spawn(move || {
                    for counter in 0..COUNT_TO {
                        loop {
                            match queue.enqueue_spin(|x| *x = Elem::$kind(counter)) {
                                Ok(()) => break,
                                Err(()) => continue
                            }
                        }
                    }
                })
            })
        }

        let a_producer = producer!(queue, A);
        let b_producer = producer!(queue, B);

        let consumer = thread::spawn(move || {
            let mut a_counter = 0;
            let mut b_counter = 0;
            loop {
                match queue.dequeue_spin(|x| *x) {
                    Ok(Elem::A(n)) if a_counter == n => a_counter += 1,
                    Ok(Elem::B(n)) if b_counter == n => b_counter += 1,
                    Ok(elem) => panic!("unexpected {:?}; a_c={}, b_c={}",
                                       elem, a_counter, b_counter),
                    Err(()) if a_counter == COUNT_TO && b_counter == COUNT_TO => break,
                    Err(()) => ()
                }
            }
        });

        a_producer.join().unwrap();
        b_producer.join().unwrap();
        consumer.join().unwrap();
    }

    #[test]
    fn test_stress_spmc() {
        let queue = Arc::new(AtomicRingBuffer::new([0usize; BUF_SIZE]));
        let results = Arc::new(Mutex::new(Vec::new()));

        macro_rules! consumer {
            ($queue:ident, $results:ident) => ({
                let queue = $queue.clone();
                let results = $results.clone();
                thread::spawn(move || {
                    let mut counter = 0;
                    loop {
                        match queue.dequeue_spin(|x| *x) {
                            Ok(x) if x == 0 => break,
                            Ok(x) if x > counter => {
                                results.lock().unwrap().push(x);
                                counter = x;
                            }
                            Ok(_) => panic!("out-of-order counter values"),
                            Err(()) => continue
                        }
                    }
                })
            })
        }

        let a_consumer = consumer!(queue, results);
        let b_consumer = consumer!(queue, results);

        let producer = thread::spawn(move || {
            for counter in (1..COUNT_TO).chain([0, 0].iter().map(|x| *x)) {
                loop {
                    match queue.enqueue_spin(|x| *x = counter) {
                        Ok(()) => break,
                        Err(()) => continue
                    }
                }
            }
        });

        producer.join().unwrap();
        a_consumer.join().unwrap();
        b_consumer.join().unwrap();

        let mut results = results.lock().unwrap();
        assert_eq!(results.len(), COUNT_TO - 1);

        results.sort();
        for counter in 0..(COUNT_TO - 1) {
            assert_eq!(results[counter], counter + 1);
        }
    }

    #[test]
    fn test_wraparound_helpers_parity() {
        let capacities = [1usize, 2, 3, 4, 5, 7, 10, 15, 16, 17, 31, 64, 100, 1000, 1024];
        for &cap in &capacities {
            let two_cap = cap * 2;
            for pos in 0..two_cap {
                let (index, full_reader) = enqueue_slot_and_full_reader(pos, cap);
                assert_eq!(index, pos % cap);
                assert_eq!(full_reader, (pos + cap) % two_cap);
                assert_eq!(wrap_index(pos, cap), pos % cap);
                assert_eq!(advance_pos(pos, cap), (pos + 1) % two_cap);
            }
        }
    }

    #[test]
    fn test_zero_capacity() {
        let queue = AtomicRingBuffer::new([0u8; 0]);
        assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
        assert_eq!(queue.enqueue(|x| *x = 1), Err(Error::Exhausted));
        assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
        assert_eq!(queue.enqueue_spin(|x| *x = 1), Err(()));
        assert_eq!(queue.dequeue_spin(|x| *x), Err(()));
    }

    #[test]
    fn test_wraparound_capacity_one() {
        let queue = AtomicRingBuffer::new([0usize; 1]);
        for i in 0..100 {
            assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
            assert_eq!(queue.enqueue(|x| *x = i), Ok(()));
            assert_eq!(queue.enqueue(|x| *x = i + 1), Err(Error::Exhausted));
            assert_eq!(queue.dequeue(|x| *x), Ok(i));
        }
        assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
    }

    #[test]
    fn test_locking_exhausted_releases_lock() {
        let queue = AtomicRingBuffer::new([0u8; 2]);
        // Exhausted dequeue must release the reader lock.
        assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
        assert_eq!(queue.dequeue_spin(|x| *x), Err(()));

        // Fill queue and verify exhausted enqueue releases the writer lock.
        assert_eq!(queue.enqueue(|x| *x = 10), Ok(()));
        assert_eq!(queue.enqueue(|x| *x = 20), Ok(()));
        assert_eq!(queue.enqueue(|x| *x = 30), Err(Error::Exhausted));
        assert_eq!(queue.enqueue_spin(|x| *x = 30), Err(()));

        // Subsequent dequeue and enqueue succeed normally.
        assert_eq!(queue.dequeue(|x| *x), Ok(10));
        assert_eq!(queue.enqueue(|x| *x = 30), Ok(()));
        assert_eq!(queue.dequeue(|x| *x), Ok(20));
        assert_eq!(queue.dequeue(|x| *x), Ok(30));
        assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
    }

    #[test]
    fn test_wraparound_parity_against_vecdeque() {
        use std::collections::VecDeque;

        let capacities = [1usize, 2, 3, 4, 5, 7, 10, 15, 16, 17, 31, 64, 100, 127, 128];
        for &cap in &capacities {
            let mut backing = vec![0usize; cap];
            let queue = AtomicRingBuffer::new(&mut backing[..]);
            let mut oracle = VecDeque::with_capacity(cap);
            let mut seq = 1usize;

            // Exercise many full/partial cycles across both [0, cap) and [cap, 2*cap)
            // halves and across the 2*cap -> 0 wraparound boundary.
            for step in 0..(cap * 6 + 17) {
                let enq_count = (step % (cap + 2)) + 1;
                for _ in 0..enq_count {
                    let expected_full = oracle.len() == cap;
                    let val = seq;
                    match queue.enqueue(|x| *x = val) {
                        Ok(()) => {
                            assert!(!expected_full, "cap={} step={}", cap, step);
                            oracle.push_back(val);
                            seq += 1;
                        }
                        Err(Error::Exhausted) => {
                            assert!(expected_full, "cap={} step={}", cap, step);
                        }
                        Err(Error::Locked) => panic!("unexpected Locked in single-threaded test"),
                    }
                }

                let deq_count = ((step * 3 + 1) % (cap + 2)) + 1;
                for _ in 0..deq_count {
                    let expected = oracle.pop_front();
                    match queue.dequeue(|x| *x) {
                        Ok(v) => assert_eq!(Some(v), expected, "cap={} step={}", cap, step),
                        Err(Error::Exhausted) => {
                            assert_eq!(None, expected, "cap={} step={}", cap, step);
                        }
                        Err(Error::Locked) => panic!("unexpected Locked in single-threaded test"),
                    }
                }
            }

            // Drain remaining items and verify exact FIFO match.
            while let Some(expected) = oracle.pop_front() {
                assert_eq!(queue.dequeue(|x| *x), Ok(expected));
            }
            assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
        }
    }

    #[test]
    fn test_stress_spsc_non_pow2() {
        const TOTAL: usize = 500_000;
        let queue = Arc::new(AtomicRingBuffer::new([0usize; 7]));
        let prod_q = queue.clone();

        let producer = thread::spawn(move || {
            for i in 1..(TOTAL + 1) {
                loop {
                    match prod_q.enqueue(|x| *x = i) {
                        Ok(()) => break,
                        Err(Error::Exhausted) => continue,
                        Err(Error::Locked) => panic!("SPSC producer observed Locked"),
                    }
                }
            }
        });

        for expected in 1..(TOTAL + 1) {
            let got = loop {
                match queue.dequeue(|x| *x) {
                    Ok(v) => break v,
                    Err(Error::Exhausted) => continue,
                    Err(Error::Locked) => panic!("SPSC consumer observed Locked"),
                }
            };
            assert_eq!(got, expected);
        }

        producer.join().unwrap();
        assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
    }

    #[test]
    fn test_stress_mpmc() {
        const PRODUCERS: usize = 4;
        const CONSUMERS: usize = 4;
        const PER_PRODUCER: usize = 100_000;
        const TOTAL: usize = PRODUCERS * PER_PRODUCER;

        // Non-power-of-two capacity exercises wraparound under heavy MPMC contention.
        let queue = Arc::new(AtomicRingBuffer::new([0usize; 13]));
        let mut prod_handles = Vec::new();
        for p in 0..PRODUCERS {
            let q = queue.clone();
            prod_handles.push(thread::spawn(move || {
                let base = p * PER_PRODUCER;
                for i in 0..PER_PRODUCER {
                    let token = base + i + 1;
                    while q.enqueue_spin(|x| *x = token).is_err() {}
                }
            }));
        }

        let mut cons_handles = Vec::new();
        for _ in 0..CONSUMERS {
            let q = queue.clone();
            cons_handles.push(thread::spawn(move || {
                let mut seen = Vec::with_capacity(PER_PRODUCER);
                while seen.len() < PER_PRODUCER {
                    if let Ok(token) = q.dequeue_spin(|x| *x) {
                        seen.push(token);
                    }
                }
                seen
            }));
        }

        for h in prod_handles {
            h.join().unwrap();
        }

        let mut all = Vec::with_capacity(TOTAL);
        for h in cons_handles {
            all.extend(h.join().unwrap());
        }

        assert_eq!(all.len(), TOTAL);
        all.sort();
        for (idx, &token) in all.iter().enumerate() {
            assert_eq!(token, idx + 1);
        }
        assert_eq!(queue.dequeue(|x| *x), Err(Error::Exhausted));
    }
}
