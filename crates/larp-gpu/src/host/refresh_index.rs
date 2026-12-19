//! The refresh batch owns the Shadow Arcs in an ordered Vec. This private
//! index maps exact live Arc identity to that Vec, never guest address or
//! resource alias. Small batches need no hash table until their fifth copy.
use super::FastMap;

const SMALL: usize = 4;
#[derive(Default)]
enum Mode {
    #[default]
    Stock,
    Inline { keys: [usize; SMALL], len: usize },
    Promoted,
}

#[derive(Default)]
pub(super) struct RefreshIndex {
    pub(super) map: FastMap<usize, usize>,
    mode: Mode,
}

impl RefreshIndex {
    /// Called only on an empty Batch from the thread-local reusable pool.
    /// Preserve any existing index mode and ownership if a caller did not drain its batch.
    pub(super) fn begin(&mut self, prefer_inline: bool, refresh_count: usize) {
        if refresh_count != 0 || !self.map.is_empty() { return; }
        self.mode = if prefer_inline { Mode::Inline { keys:[0;SMALL], len:0 } } else { Mode::Stock };
    }

    /// Returns (slot, needs-new-entry). Inline identity order is identical
    /// to the same Vec in stock mode. Promotion does not move that Vec.
    pub(super) fn entry(&mut self, key: usize, next: usize) -> (usize,bool) {
        match &mut self.mode {
            Mode::Stock => {
                if let Some(&v)=self.map.get(&key) { return (v,false); }
                self.map.insert(key,next);
                return (next,true);
            }
            Mode::Inline {keys,len} => {
                debug_assert_eq!(*len,next);
                if let Some(i)=keys[..*len].iter().rposition(|&k|k==key) { return (i,false); }
                if *len<SMALL {
                    keys[*len]=key;
                    *len+=1;
                    return (next,true);
                }
                debug_assert!(self.map.is_empty());
                self.map.extend(keys.iter().copied().enumerate().map(|(i,k)|(k,i)));
                self.mode=Mode::Promoted;
            }
            Mode::Promoted => {}
        }
        // In the opted-in promoted path a miss needs only one hash probe;
        // the authority and insertion index are unchanged.
        use std::collections::hash_map::Entry;
        match self.map.entry(key) {
            Entry::Occupied(o)=>(*o.get(),false),
            Entry::Vacant(v)=>{v.insert(next);(next,true)}
        }
    }

    pub(super) fn contains(&self,key: usize)->bool {
        match &self.mode {
            Mode::Inline{keys,len}=>keys[..*len].contains(&key),
            _=>self.map.contains_key(&key),
        }
    }

    /// The owner performs the same Vec::swap_remove after this succeeds.
    pub(super) fn remove(&mut self,key:usize)->Option<usize> {
        match &mut self.mode {
            Mode::Inline{keys,len}=>{
                let at=keys[..*len].iter().position(|&k|k==key)?;
                *len-=1;
                keys[at]=keys[*len];
                Some(at)
            }
            _=>self.map.remove(&key),
        }
    }

    /// The last Gathered took the vacated slot. Inline remove already
    /// mirrored that exact move; all other modes repair the hash index.
    pub(super) fn moved(&mut self,key:usize,at:usize) {
        match &self.mode {
            Mode::Inline{keys,len}=>{
                debug_assert!(at<*len && keys[at]==key);
            }
            _=>{self.map.insert(key,at);}
        }
    }

    /// Same stock boundary, before consuming any Gathered payload. Reset the
    /// accelerated mode to a tiny empty epoch but keep the hash allocation
    /// for the next larger group, exactly where the old pool kept it.
    pub(super) fn clear(&mut self) {
        match &mut self.mode {
            Mode::Stock=>self.map.clear(),
            Mode::Inline{len,..}=>{ *len=0; }
            Mode::Promoted=>{
                self.map.clear();
                self.mode=Mode::Inline{keys:[0;SMALL],len:0};
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn append(idx:&mut RefreshIndex, model:&mut Vec<usize>, key:usize) {
        let expected=model.iter().position(|&x|x==key);
        let (at,new)=idx.entry(key,model.len());
        assert_eq!((at,new),(expected.unwrap_or(model.len()),expected.is_none()));
        if new { model.push(key); }
        assert!(idx.contains(key));
    }
    fn drop_at(idx:&mut RefreshIndex, model:&mut Vec<usize>,key:usize) {
        let expected=model.iter().position(|&x|x==key);
        assert_eq!(idx.remove(key),expected);
        if let Some(at)=expected {
            assert_eq!(model.swap_remove(at),key);
            if let Some(&m)=model.get(at) {idx.moved(m,at);}
        }
        assert!(!idx.contains(key));
    }
    #[test]
    fn inline_promote_remove_and_reuse_preserve_exact_keys() {
        let mut idx=RefreshIndex::default();
        idx.begin(true,0);
        let mut v=Vec::new();
        // 0 is legitimate for this abstract model; similar address bits and
        // repeated old owners must not collide on a reused array slot.
        for k in [0,5,0,9,13,9,29,5] {append(&mut idx,&mut v,k);}
        drop_at(&mut idx,&mut v,5);
        append(&mut idx,&mut v,29);
        drop_at(&mut idx,&mut v,0);
        append(&mut idx,&mut v,5);
        assert!(matches!(idx.mode,Mode::Promoted));
        idx.clear();v.clear();
        assert!(idx.map.is_empty());
        for k in [usize::MAX,0,3,7] {append(&mut idx,&mut v,k);}
        drop_at(&mut idx,&mut v,0);
        append(&mut idx,&mut v,7);
        append(&mut idx,&mut v,0);
        assert!(matches!(idx.mode,Mode::Inline{len:4,..}));
        for k in [usize::MAX,0,3,7] {drop_at(&mut idx,&mut v,k);}
        assert!(idx.map.is_empty());
        assert!(v.is_empty());
    }
    #[test]
    fn late_enable_does_not_forget_a_live_stock_entry_and_off_stays_stock() {
        let mut idx=RefreshIndex::default();
        let mut v=Vec::new();
        for k in 0..5 {append(&mut idx,&mut v,k);}
        idx.begin(true,5);
        assert!(matches!(idx.mode,Mode::Stock));
        append(&mut idx,&mut v,4);
        drop_at(&mut idx,&mut v,2);
        idx.clear();v.clear();
        idx.begin(false,0);
        for k in [31,31,42,18,44,55] {append(&mut idx,&mut v,k);}
        assert!(matches!(idx.mode,Mode::Stock));
        assert_eq!(v.len(),idx.map.len());
    }
}

