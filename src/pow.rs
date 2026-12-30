// SHA3-512 (FIPS 202). The challenge is fixed for a job; absorb its
// complete rate blocks once and copy the resulting state for each nonce.
pub const CHALLENGE_SIZE: usize = 2925;
// Bytes absorbed by each permutation, and constants of Keccak-f[1600].
const RATE: usize = 72;
const ROUNDS: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];
const ROTATIONS: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

// Applies the 24 rounds of Keccak-f[1600] to the state.
fn permute(a: &mut [u64; 25]) {
    for rc in ROUNDS {
        // Theta: mix the parity of the columns.
        let mut c = [0; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                a[x + 5 * y] ^= d;
            }
        }
        // Rho and pi: rotate and move the lanes.
        let mut b = [0; 25];
        for x in 0..5 {
            for y in 0..5 {
                let i = x + 5 * y;
                b[y + 5 * ((2 * x + 3 * y) % 5)] = a[i].rotate_left(ROTATIONS[i]);
            }
        }
        // Chi: the only step that is not linear.
        for y in 0..5 {
            for x in 0..5 {
                a[x + 5 * y] = b[x + 5 * y] ^ (!b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
            }
        }
        // Iota: break the symmetry between rounds.
        a[0] ^= rc;
    }
}

// Adds one complete block to the state and permutes it.
fn absorb(state: &mut [u64; 25], block: &[u8]) {
    for (lane, word) in state.iter_mut().zip(block.chunks_exact(8)) {
        *lane ^= u64::from_le_bytes(word.try_into().unwrap());
    }
    permute(state);
}

// Challenge with its fixed part already hashed.
pub struct Challenge {
    state: [u64; 25],
    tail: [u8; RATE],
    target: [u8; 64],
}

impl Challenge {
    // Absorbs the 40 complete blocks and prepares the last one with the
    // padding.
    pub fn new(bytes: &[u8; CHALLENGE_SIZE]) -> Self {
        let mut state = [0; 25];
        let mut blocks = bytes.chunks_exact(RATE);
        for block in &mut blocks {
            absorb(&mut state, block);
        }
        let mut tail = [0; RATE];
        tail[..blocks.remainder().len()].copy_from_slice(blocks.remainder());
        // SHA3 padding after the 16 bytes reserved for the nonce.
        tail[CHALLENGE_SIZE % RATE + 16] = 0x06;
        tail[RATE - 1] |= 0x80;
        Self {
            state,
            tail,
            // The target is the last field of the challenge.
            target: bytes[2861..].try_into().unwrap(),
        }
    }

    // The target is part of the hashed challenge. Replace only the compared
    // copy to test the boundary around a known digest.
    #[cfg(test)]
    pub fn with_target(mut self, target: [u8; 64]) -> Self {
        self.target = target;
        self
    }

    // Portable byte representation for the OpenCL kernel. All lanes are
    // little-endian, while the nonce and target retain protocol byte order.
    pub fn device_input(&self, nonce: u128) -> [u8; 352] {
        let mut input = [0; 352];
        for (word, lane) in input[..200].chunks_exact_mut(8).zip(self.state) {
            word.copy_from_slice(&lane.to_le_bytes());
        }
        input[200..272].copy_from_slice(&self.tail);
        input[272..336].copy_from_slice(&self.target);
        input[336..].copy_from_slice(&nonce.to_be_bytes());
        input
    }

    // Returns the SHA3-512 digest of the challenge followed by the nonce.
    pub fn digest(&self, nonce: u128) -> [u8; 64] {
        let mut state = self.state;
        let mut tail = self.tail;
        let offset = CHALLENGE_SIZE % RATE;
        tail[offset..offset + 16].copy_from_slice(&nonce.to_be_bytes());
        absorb(&mut state, &tail);
        let mut digest = [0; 64];
        for (word, lane) in digest.chunks_exact_mut(8).zip(state) {
            word.copy_from_slice(&lane.to_le_bytes());
        }
        digest
    }

    // Reports whether the digest is below the target. Arrays compare as
    // big-endian numbers.
    pub fn qualifies(&self, nonce: u128) -> bool {
        self.digest(nonce) < self.target
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    // The nonce qualifies below its digest plus one, not at the digest.
    pub fn boundary(raw: &[u8; CHALLENGE_SIZE], nonce: u128) -> [(Challenge, bool); 2] {
        let equal = Challenge::new(raw).digest(nonce);
        let mut above = equal;
        for byte in above.iter_mut().rev() {
            *byte = byte.wrapping_add(1);
            if *byte != 0 {
                break;
            }
        }
        [
            (Challenge::new(raw).with_target(equal), false),
            (Challenge::new(raw).with_target(above), true),
        ]
    }

    #[test]
    fn strict_target() {
        let raw = std::array::from_fn(|i| (i % 251) as u8);
        for nonce in [0, u64::MAX as u128, u128::MAX] {
            for (challenge, expected) in boundary(&raw, nonce) {
                assert_eq!(challenge.qualifies(nonce), expected);
            }
        }
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn protocol_vector() {
        let mut raw = [0; CHALLENGE_SIZE];
        for (i, value) in [(0, 1), (8, 7), (80, 100), (88, 110), (2860, 2)] {
            raw[i] = value;
        }
        raw[2861..].fill(255);
        let challenge = Challenge::new(&raw);
        let nonce = 0x000102030405060708090a0b0c0d0e0f;
        assert_eq!(
            hex(&challenge.digest(nonce)),
            "7f7bd59c1207951e7acb03edbcef81f52d3d93e1f2edb582024eddcee8ee1f8c4f69bfe5f490988a863ac9bce804687154d04c1e5cc39bcbc1877409dab47db1"
        );
        assert!(challenge.qualifies(nonce));
        assert!(!Challenge::new(&[0; CHALLENGE_SIZE]).qualifies(nonce));
    }

    #[test]
    fn independent_vectors() {
        let challenge = Challenge::new(&[0; CHALLENGE_SIZE]);
        assert_eq!(
            hex(&challenge.digest(0)),
            "cfda14d847f42c7b26a78aea15ee1d3f4b5a3787b29dea44d7a8e3731c1e7081613d0888d5dd42f6dec284fff06bf18b53333bbbad6c1725b10add4b745738df"
        );
        let raw = std::array::from_fn(|i| (i % 251) as u8);
        assert_eq!(
            hex(&Challenge::new(&raw).digest(u128::MAX)),
            "cd4c79b11e938b02843f25c8c5917bd84e2c64fddb5a5e1f568d6fb70dab6e413607505766a833875e39a1c7860664cec59f89d439602fb5534c913bcdc05d23"
        );
    }
}
