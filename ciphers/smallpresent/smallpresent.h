#ifndef LIBFWHT_CIPHERS_SMALLPRESENT_SMALLPRESENT_H
#define LIBFWHT_CIPHERS_SMALLPRESENT_SMALLPRESENT_H

#include <stddef.h>
#include <stdint.h>

#define SMALLPRESENT_KEY_BYTES 10u
#define SMALLPRESENT_MAX_NS 16u
#define SMALLPRESENT_MAX_EXACT_NS 7u
#define SMALLPRESENT_MAX_ROUNDS 255u

typedef struct {
    uint64_t round_keys[SMALLPRESENT_MAX_ROUNDS + 1u];
    unsigned int ns;
    unsigned int rounds;
} smallpresent_schedule_t;

int smallpresent_init_schedule(smallpresent_schedule_t* schedule,
                               const uint8_t master_key[SMALLPRESENT_KEY_BYTES],
                               unsigned int ns,
                               unsigned int rounds);
uint64_t smallpresent_encrypt_block(const smallpresent_schedule_t* schedule,
                                    uint64_t plaintext);
uint64_t smallpresent_decrypt_block(const smallpresent_schedule_t* schedule,
                                    uint64_t ciphertext);
uint64_t smallpresent_block_mask(unsigned int ns);
size_t smallpresent_domain_size(unsigned int ns);

#endif