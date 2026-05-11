# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-05-11

### Added
- `RobinHoodMap<K, V>` with thread-safe `SpinMutex` (`Send + Sync`)
- Robin Hood displacement with Distance from Home (DfH) tracking
- SoA memory layout (Meta, Keys, Values) with 64-byte alignment
- `xxh3_64` hashing via `xxhash-rust`
- Full Entry API (`Occupied`, `Vacant`, `or_insert`, `and_modify`)
- Iterator suite: `iter`, `iter_mut`, `keys`, `values`, `drain`
- `proptest` property-based validation for resize & backward shift invariants
- `criterion` benchmark suite vs `std::HashMap` & `hashbrown`
- Strict `rustdoc` & `clippy` compliance pipeline
