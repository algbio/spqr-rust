//! Lists which nodes were merged into each tree node.
//! A single member is stored inline. Only real S with S or P with P merges need a list.

pub(super) struct NormalizedMembers {
    inline: bool,
    directory: Vec<u32>,
    values: Vec<u32>,
}

impl NormalizedMembers {
    pub(super) fn heap_bytes(&self) -> u64 {
        (std::mem::size_of::<u32>() * (self.directory.capacity() + self.values.capacity())) as u64
    }

    const LIST: u32 = 1u32 << 31;

    pub(super) fn dense(offsets: Vec<u32>, members: Vec<u32>) -> Option<Self> {
        if offsets.first().copied() != Some(0)
            || offsets.last().copied()? as usize != members.len()
            || !offsets.windows(2).all(|v| v[0] < v[1]) {
            return None;
        }
        Some(Self { inline: false, directory: offsets, values: members })
    }

    /// Builds the sparse form, or None when there are too many merges or the tree is too wide.
    pub(super) fn sparse(representative: &[u32], old_to_group: &[u32],
                         groups: usize) -> Option<Self> {
        let n = representative.len();
        // entries and offsets use the low 31 bits, whatever the graph id width
        if n == 0 || n >= Self::LIST as usize || old_to_group.len() != n || groups == 0 {
            return None;
        }
        let merged = n.checked_sub(groups)?;
        if merged > (n / 32).max(8) { return None; }
        let mut directory = Vec::with_capacity(groups);
        let mut extra = Vec::with_capacity(merged);
        for (raw, &rep) in representative.iter().enumerate() {
            let group = *old_to_group.get(raw)?;
            if group as usize >= groups || rep as usize >= n { return None; }
            if rep == raw as u32 {
                if group as usize != directory.len() { return None; }
                directory.push(rep);
            } else {
                if representative[rep as usize] != rep
                    || old_to_group[rep as usize] != group { return None; }
                extra.push((group, raw as u32));
            }
        }
        if directory.len() != groups || extra.len() != merged { return None; }
        // The kept node goes first, then the others by node id. A stable radix pass keeps that order without a sort
        let mut scratch = vec![(0u32,0u32); extra.len()];
        for shift in [0u32,8,16,24] {
            let mut next = [0usize;256];
            for &(group,_) in &extra { next[((group>>shift)&255) as usize] += 1; }
            let mut sum=0;
            for count in &mut next { let size=*count;*count=sum;sum+=size; }
            for &item in &extra {
                let bucket=((item.0>>shift)&255) as usize;
                scratch[next[bucket]]=item;next[bucket]+=1;
            }
            std::mem::swap(&mut extra,&mut scratch);
        }
        drop(scratch);
        let mut values = Vec::with_capacity(merged.saturating_mul(3));
        let mut i = 0;
        while i < extra.len() {
            let group = extra[i].0 as usize;
            let mut j = i + 1;
            while j < extra.len() && extra[j].0 as usize == group { j += 1; }
            let offset = u32::try_from(values.len()).ok()?;
            if offset >= Self::LIST { return None; }
            let survivor = *directory.get(group)?;
            if survivor & Self::LIST != 0 { return None; }
            values.push(u32::try_from(j - i + 1).ok()?);
            values.push(survivor);
            values.extend(extra[i..j].iter().map(|p| p.1));
            directory[group] = Self::LIST | offset;
            i = j;
        }
        Some(Self { inline: true, directory, values })
    }

    pub(super) fn len(&self) -> usize {
        if self.inline { self.directory.len() } else { self.directory.len().saturating_sub(1) }
    }

    #[inline]
    pub(super) fn get(&self, group: usize) -> Option<&[u32]> {
        let entry = self.directory.get(group)?;
        if self.inline {
            if entry & Self::LIST == 0 { return Some(std::slice::from_ref(entry)); }
            let offset = (entry & !Self::LIST) as usize;
            let count = *self.values.get(offset)? as usize;
            if count < 2 { return None; }
            let begin = offset.checked_add(1)?;
            self.values.get(begin..begin.checked_add(count)?)
        } else {
            let end = *self.directory.get(group.checked_add(1)?)? as usize;
            self.values.get(*entry as usize..end)
        }
    }

    #[inline]
    pub(super) fn single(&self, group: usize) -> Option<u32> {
        let entry = *self.directory.get(group)?;
        if self.inline { return (entry & Self::LIST == 0).then_some(entry); }
        let end = *self.directory.get(group.checked_add(1)?)?;
        if end != entry.checked_add(1)? { return None; }
        self.values.get(entry as usize).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::NormalizedMembers;
    fn compare(reps: &[u32]) {
        let roots: Vec<_> = reps.iter().enumerate().filter_map(|(i,&r)| (i as u32 == r).then_some(r)).collect();
        let mut group_by_raw = vec![0;reps.len()];
        let mut expected = Vec::new();
        for (group, &root) in roots.iter().enumerate() {
            let mut list = vec![root];
            for (raw,&rep) in reps.iter().enumerate() {
                if rep == root {
                    group_by_raw[raw] = group as u32;
                    if raw as u32 != root { list.push(raw as u32); }
                }
            }
            expected.push(list);
        }
        let mut offsets=vec![0];let mut values=Vec::new();
        for list in &expected { values.extend(list);offsets.push(values.len() as u32); }
        let dense=NormalizedMembers::dense(offsets,values).unwrap();
        let sparse=NormalizedMembers::sparse(reps,&group_by_raw,roots.len());
        for storage in std::iter::once(&dense).chain(sparse.iter()) {
            assert_eq!(storage.len(),expected.len());
            for (group,list) in expected.iter().enumerate() {
                assert_eq!(storage.get(group),Some(list.as_slice()));
                assert_eq!(storage.single(group),if list.len()==1 {Some(list[0])} else {None});
            }
            assert!(storage.get(expected.len()).is_none());
            assert!(storage.single(expected.len()).is_none());
            assert!(storage.get(usize::MAX).is_none());
        }
    }
    #[test]
    fn sp_compress_inline_members_match_survivor_first_dense_order() {
        for n in 1..80u32 {
            compare(&(0..n).collect::<Vec<_>>());
            for root in 0..n {
                let mut reps:Vec<_>=(0..n).collect();
                if n>1 {reps[((root+1)%n) as usize]=root;}
                compare(&reps);
                compare(&vec![root;n as usize]);
            }
        }
        for seed in 0..256usize {
            let n=1024;let mut reps:Vec<_>=(0..n as u32).collect();
            for k in 0..seed%24 {
                let raw=64+k*31;let root=(seed*7+k*3)%61;
                reps[raw]=root as u32;
            }
            compare(&reps);
        }
    }
    #[test]
    fn sp_compress_inline_members_reject_invalid_domains() {
        assert!(NormalizedMembers::sparse(&[],&[],0).is_none());
        assert!(NormalizedMembers::sparse(&[0,7],&[0,0],1).is_none());
        assert!(NormalizedMembers::dense(vec![0,0],vec![]).is_none());
        let rows=NormalizedMembers {inline:true,directory:vec![1u32<<31],values:vec![3,0]};
        assert!(rows.get(0).is_none());assert!(rows.single(0).is_none());
    }
}
