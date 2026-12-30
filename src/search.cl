// OpenCL C 1.2. One work item per nonce; no cross-item writes or atomics.
// Constants of Keccak-f[1600], equal to those in pow.rs.
__constant ulong ROUND_CONSTANTS[24] = {
    0x0000000000000001UL,
    0x0000000000008082UL,
    0x800000000000808aUL,
    0x8000000080008000UL,
    0x000000000000808bUL,
    0x0000000080000001UL,
    0x8000000080008081UL,
    0x8000000000008009UL,
    0x000000000000008aUL,
    0x0000000000000088UL,
    0x0000000080008009UL,
    0x000000008000000aUL,
    0x000000008000808bUL,
    0x800000000000008bUL,
    0x8000000000008089UL,
    0x8000000000008003UL,
    0x8000000000008002UL,
    0x8000000000000080UL,
    0x000000000000800aUL,
    0x800000008000000aUL,
    0x8000000080008081UL,
    0x8000000000008080UL,
    0x0000000080000001UL,
    0x8000000080008008UL,
};
__constant uint ROTATIONS[25] = {
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
};

// Rotates a lane to the left. A shift of 64 bits would be undefined.
static ulong rol64(ulong v, uint n) {
    return n == 0 ? v : (v << n) | (v >> (64 - n));
}

// Applies the 24 rounds of Keccak-f[1600]. It mirrors permute in pow.rs.
static void permute(ulong a[25]) {
    for (uint round = 0; round < 24; ++round) {
        ulong c[5], b[25];
        for (uint x = 0; x < 5; ++x)
            c[x] = a[x] ^ a[x+5] ^ a[x+10] ^ a[x+15] ^ a[x+20];
        for (uint x = 0; x < 5; ++x) {
            ulong d = c[(x+4)%5] ^ rol64(c[(x+1)%5], 1);
            for (uint y = 0; y < 5; ++y) a[x+5*y] ^= d;
        }
        for (uint x = 0; x < 5; ++x)
            for (uint y = 0; y < 5; ++y)
                b[y+5*((2*x+3*y)%5)] = rol64(a[x+5*y], ROTATIONS[x+5*y]);
        for (uint y = 0; y < 5; ++y)
            for (uint x = 0; x < 5; ++x)
                a[x+5*y] = b[x+5*y] ^ (~b[(x+1)%5+5*y] & b[(x+2)%5+5*y]);
        a[0] ^= ROUND_CONSTANTS[round];
    }
}

// Reads eight bytes as a big-endian integer.
static ulong load_be(__global const uchar *p) {
    ulong n = 0;
    for (uint i = 0; i < 8; ++i) n = (n << 8) | p[i];
    return n;
}

// Tests one nonce per work item. The input has 352 bytes: state (0), last
// block (200), target (272) and first nonce (336). The output has one flag
// per nonce, followed by the digest of the first one.
__kernel void search(__global const uchar *input, __global uchar *output) {
    size_t gid = get_global_id(0);
    // Add the index of the item to the 128-bit nonce, with carry.
    ulong high = load_be(input + 336), low = load_be(input + 344);
    ulong next = low + (ulong)gid;
    high += (next < low);
    low = next;
    // Load the lanes byte by byte, so the byte order of the device does not
    // matter.
    ulong a[25];
    for (uint i = 0; i < 25; ++i) {
        ulong v = 0;
        for (uint j = 0; j < 8; ++j) v |= (ulong)input[8*i+j] << (8*j);
        a[i] = v;
    }
    // The immutable tail contains the SHA3 padding and a zero nonce slot.
    for (uint i = 0; i < 72; ++i) {
        uchar v = input[200+i];
        if (i >= 45 && i < 53) v = (uchar)(high >> (8*(52-i)));
        if (i >= 53 && i < 61) v = (uchar)(low >> (8*(60-i)));
        a[i/8] ^= (ulong)v << (8*(i%8));
    }
    permute(a);
    // Compare the digest with the target from the most significant byte.
    int comparison = 0;
    for (uint i = 0; i < 64; ++i) {
        uchar d = (uchar)(a[i/8] >> (8*(i%8)));
        if (gid == 0) output[get_global_size(0)+i] = d;
        if (comparison == 0 && d != input[272+i])
            comparison = d < input[272+i] ? -1 : 1;
    }
    output[gid] = comparison < 0 ? 1 : 0;
}
