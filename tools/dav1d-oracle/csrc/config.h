/* What dav1d's meson build would write. An ARCH_ or HAVE_ name that is not
 * here counts as 0. build.rs defines DAV1D_ORACLE_ASM for a build with
 * assembly. The assembly for Arm includes this file too. */
#ifndef DAV1D_ORACLE_CONFIG_H
#define DAV1D_ORACLE_CONFIG_H

#define CONFIG_8BPC 1
#define CONFIG_16BPC 1
#define CONFIG_LOG 0
#define TRIM_DSP_FUNCTIONS 0

#ifdef DAV1D_ORACLE_ASM
#define HAVE_ASM 1
#if defined(__aarch64__)
#define ARCH_AARCH64 1
/* Every extension is assembled; dav1d asks the processor which it may use. */
#define AS_ARCH_LEVEL armv8.6-a+crc
#define HAVE_AS_ARCH_DIRECTIVE 1
#define HAVE_AS_ARCHEXT_DOTPROD_DIRECTIVE 1
#define HAVE_AS_ARCHEXT_I8MM_DIRECTIVE 1
#define HAVE_AS_ARCHEXT_SVE_DIRECTIVE 1
#define HAVE_AS_ARCHEXT_SVE2_DIRECTIVE 1
#define HAVE_DOTPROD 1
#define HAVE_I8MM 1
#define HAVE_SVE 1
#define HAVE_SVE2 1
#if defined(__linux__)
#define HAVE_GETAUXVAL 1
#endif
#else
#define ARCH_X86 1
#define ARCH_X86_64 1
#endif
#ifdef __APPLE__
#define PREFIX 1
#endif
#else
#define HAVE_ASM 0
#endif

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
