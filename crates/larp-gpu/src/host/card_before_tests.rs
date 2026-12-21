use super::{card_copy_meet, copy_resources_disjoint_from_dirty};

#[test]
fn card_copies_merge_only_when_both_resources_are_disjoint_from_dirty_buffers() {
    assert!(copy_resources_disjoint_from_dirty(
        [10usize, 20].into_iter(),
        30,
        40
    ));
    assert!(!copy_resources_disjoint_from_dirty(
        [10usize, 20].into_iter(),
        10,
        40
    ));
    assert!(!copy_resources_disjoint_from_dirty(
        [10usize, 20].into_iter(),
        30,
        20
    ));
}

#[test]
fn empty_dirty_set_is_vacuously_disjoint() {
    assert!(copy_resources_disjoint_from_dirty(
        std::iter::empty(),
        30,
        40
    ));
}

#[test]
fn submissions_are_counted_by_what_their_card_lists_hold() {
    assert_eq!(card_copy_meet(false, false, false), None);
    assert_eq!(card_copy_meet(true, false, false), Some(0));
    assert_eq!(card_copy_meet(false, true, false), Some(1));
    assert_eq!(card_copy_meet(true, true, true), Some(2));
    assert_eq!(card_copy_meet(true, true, false), Some(3));
}
