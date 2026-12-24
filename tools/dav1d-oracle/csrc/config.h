/* What dav1d's meson build would write, for a build without assembly. An
 * ARCH_ or HAVE_ name that is not here counts as 0. */
#ifndef DAV1D_ORACLE_CONFIG_H
#define DAV1D_ORACLE_CONFIG_H

#define CONFIG_8BPC 1
#define CONFIG_16BPC 1
#define CONFIG_LOG 0
#define HAVE_ASM 0
#define TRIM_DSP_FUNCTIONS 0

#ifdef _WIN32
#define _WIN32_WINNT 0x0601
#define UNICODE 1
#define _UNICODE 1
#else
#define HAVE_POSIX_MEMALIGN 1
#define HAVE_UNISTD_H 1
#endif

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define ENDIANNESS_BIG 1
#else
#define ENDIANNESS_BIG 0
#endif

#endif
