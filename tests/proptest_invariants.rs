//! Property-based tests for `RobinHoodMap` invariants.
//!
//! Uses `proptest` to verify correctness under random inputs, including
//! resize triggers, backward shift deletion, and duplicate handling.
//!
//! All lookups use `with_key` closure pattern per thread-safety contract.

#![cfg(test)]

use proptest::prelude::*;
use robinxx_map::RobinHoodMap;
use std::collections::BTreeMap;

proptest! {
    /// Verifies that insert/with_key/len maintain consistency after random insertions.
    #[test]
    fn test_insert_with_key_len_invariant(ops: Vec<(u32, i32)>) {
        let map = RobinHoodMap::new();
        let mut reference = BTreeMap::new();

        for (k, v) in ops {
            let _= map.insert(k, v);
            reference.insert(k, v);
        }

        prop_assert_eq!(map.len(), reference.len());

        for (k, v) in reference {
            let retrieved = map.with_key(&k, |val| *val);
            prop_assert_eq!(retrieved, Some(v));
        }
    }

    /// Verifies that resize does not lose or corrupt data.
    #[test]
    fn test_resize_data_preservation(count in 128..2048usize) {
        let map = RobinHoodMap::new();
        let mut reference = BTreeMap::new();

        for i in 0..count {
            let k = i as u32;
            let v = (i * 13) as i32;
          let _=   map.insert(k, v);
            reference.insert(k, v);
        }

        // Implicitly triggers multiple resizes
        prop_assert_eq!(map.len(), count);

        for (k, v) in reference {
            let retrieved = map.with_key(&k, |val| *val);
            prop_assert_eq!(retrieved, Some(v));
        }
    }

    /// Verifies backward shift deletion correctness and absence of tombstones.
    #[test]
    fn test_remove_backward_shift_integrity(keys: Vec<u32>) {
        let map = RobinHoodMap::new();
        let mut present = BTreeMap::new();

        for k in keys {
          let  _ =   map.insert(k, k as i32);
            present.insert(k, k as i32);
        }

        // Remove every 3rd key to force shift chains
        let to_remove: Vec<u32> = present.keys().cloned().step_by(3).collect();

        for k in &to_remove {
            prop_assert!(map.remove(k));
            present.remove(k);
        }

        // Verify remaining keys via with_key
        for (k, v) in &present {
            let retrieved = map.with_key(k, |val| *val);
            prop_assert_eq!(retrieved, Some(*v));
        }

        // Verify removed keys return None
        for k in to_remove {
            let retrieved = map.with_key(&k, |val| *val);
            prop_assert_eq!(retrieved, None);
        }

        prop_assert_eq!(map.len(), present.len());
    }

    /// Verifies duplicate insert behavior (returns false, preserves original).
    #[test]
    fn test_duplicate_insert_handling(dups: Vec<(u32, i32, i32)>) {
        let map = RobinHoodMap::new();

        for (k, v1, v2) in dups {
            let _ = map.insert(k, v1);
            let inserted_again = map.insert(k, v2);
            prop_assert!(!inserted_again);

            // Original value preserved
            let retrieved = map.with_key(&k, |val| *val);
            prop_assert_eq!(retrieved, Some(v1));
        }
    }

    /// Verifies with_key_mut mutation semantics under random operations.
    #[test]
    fn test_with_key_mut_mutation_invariant(ops: Vec<(u32, i32)>) {
        let map = RobinHoodMap::new();
        let mut reference = BTreeMap::new();

        for (k, v) in ops {
            if v >= 0 {
                // Insert or update
               let _= map.insert(k, v);
                reference.insert(k, v);
            } else {
                // Mutate existing via with_key_mut
                let _ = map.with_key_mut(&k, |val| *val += v.abs());
                if let Some(ref_val) = reference.get_mut(&k) {
                    *ref_val += v.abs();
                }
            }
        }

        prop_assert_eq!(map.len(), reference.len());

        for (k, v) in reference {
            let retrieved = map.with_key(&k, |val| *val);
            prop_assert_eq!(retrieved, Some(v));
        }
    }
}
