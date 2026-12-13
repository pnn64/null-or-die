#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelTarget {
    Digest,
    Accumulator,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiasKernel {
    Rising,
    Loudest,
}
