//! Checked row-major projection plans for Modelica arrays. A selector is a
//! one-based list, or empty for the full axis. Rank is retained in the caller.
use std::slice;

const MAX: usize = 2_000_000;

fn project(dims: &[usize], lengths: &[usize], indices: &[usize], offsets: &mut [usize]) -> Option<()> {
    if dims.len() != lengths.len() || dims.len()>16 { return None; }
    let mut src=1usize;
    let mut dst=1usize;
    let mut cursor=0usize;
    for (&d,&n) in dims.iter().zip(lengths) {
        src=src.checked_mul(d)?;
        dst=dst.checked_mul(if n==0 {d} else {n})?;
        if src>MAX || dst>MAX || d==0 { return None; }
        let end=cursor.checked_add(n)?;
        for &ix in indices.get(cursor..end)? {
            if ix==0 || ix>d { return None; }
        }
        cursor=end;
    }
    if dst!=offsets.len() || cursor!=indices.len() {return None;}
    for (j,slot) in offsets.iter_mut().enumerate() {
        let (mut divisor,mut pos,mut at)=(dst,0,0);
        for (&d,&n) in dims.iter().zip(lengths) {
            let width=if n==0 {d} else {n};
            divisor/=width;
            let index=(j/divisor)%width;
            let coord=if n==0 {index} else {indices[at+index]-1};
            pos=pos*d+coord;
            at+=n;
        }
        *slot=pos;
    }
    Some(())
}

/// The host passes non-overlapping contiguous size_t buffers of the given
/// lengths. All input buffers outlive this call. No reference is retained.
#[no_mangle]
pub unsafe extern "C" fn ff_project(rank:usize,dims:*const usize, lengths:*const usize,
    n:usize,indices:*const usize, count:usize, out:*mut usize)->i32 {
    if rank>16 || n>MAX || count>MAX || dims.is_null() || lengths.is_null() ||
        indices.is_null() || out.is_null(){return -1;}
    let valid=project(slice::from_raw_parts(dims,rank),slice::from_raw_parts(lengths,rank),
        slice::from_raw_parts(indices,n),slice::from_raw_parts_mut(out,count));
    if valid.is_some(){0}else{-1}
}
#[test]
fn projection_and_validation(){
    let mut out=[0;4];
    assert!(project(&[2,3],&[0,2],&[3,1],&mut out).is_some());
    assert_eq!(out,[2,0,5,3]);
    assert!(project(&[2,3],&[0,2],&[0,1],&mut out).is_none());
    assert!(project(&[2,3],&[0,2],&[2,4],&mut out).is_none());
    assert!(project(&[usize::MAX,3],&[0,2],&[2,1],&mut out).is_none());
}
