/*
===========================================================================

Doom 3 GPL Source Code
Copyright (C) 1999-2011 id Software LLC

===========================================================================
*/

#include "sys/platform.h"
#include "idlib/math/Simd_RVV.h"
#include "idlib/math/Vector.h"
#include "idlib/math/Plane.h"
#include "idlib/math/Matrix.h"
#include "idlib/geometry/DrawVert.h"
#include "idlib/geometry/JointTransform.h"
#include "renderer/Model.h"

#if defined(__riscv_vector)
#include <stdint.h>
#include <riscv_vector.h>
#endif

const char * VPCALL idSIMD_RVV::GetName( void ) const {
#if defined(__riscv_vector)
	return "RVV";
#else
	return "RISC-V generic";
#endif
}

#if defined(__riscv_vector)

static ID_INLINE const float *RVV_Vec2Ptr( const idVec2 *v, int component ) {
	return v[0].ToFloatPtr() + component;
}

static ID_INLINE const float *RVV_Vec3Ptr( const idVec3 *v, int component ) {
	return v[0].ToFloatPtr() + component;
}

static ID_INLINE const float *RVV_PlanePtr( const idPlane *p, int component ) {
	return p[0].ToFloatPtr() + component;
}

static ID_INLINE const float *RVV_DrawVertXYZPtr( const idDrawVert *v, int component ) {
	return v[0].xyz.ToFloatPtr() + component;
}

void VPCALL idSIMD_RVV::Add( float *dst, const float constant, const float *src, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vlmax );
		v = __riscv_vfadd_vf_f32m8( v, constant, vlmax );
		__riscv_vse32_v_f32m8( dst + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vl );
		v = __riscv_vfadd_vf_f32m8( v, constant, vl );
		__riscv_vse32_v_f32m8( dst + i, v, vl );
	}
}

void VPCALL idSIMD_RVV::Add( float *dst, const float *src0, const float *src1, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vlmax );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vlmax );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfadd_vv_f32m8( v0, v1, vlmax ), vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vl );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vl );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfadd_vv_f32m8( v0, v1, vl ), vl );
	}
}

void VPCALL idSIMD_RVV::Sub( float *dst, const float constant, const float *src, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vlmax );
		v = __riscv_vfrsub_vf_f32m8( v, constant, vlmax );
		__riscv_vse32_v_f32m8( dst + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vl );
		v = __riscv_vfrsub_vf_f32m8( v, constant, vl );
		__riscv_vse32_v_f32m8( dst + i, v, vl );
	}
}

void VPCALL idSIMD_RVV::Sub( float *dst, const float *src0, const float *src1, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vlmax );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vlmax );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfsub_vv_f32m8( v0, v1, vlmax ), vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vl );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vl );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfsub_vv_f32m8( v0, v1, vl ), vl );
	}
}

void VPCALL idSIMD_RVV::Mul( float *dst, const float constant, const float *src, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vlmax );
		v = __riscv_vfmul_vf_f32m8( v, constant, vlmax );
		__riscv_vse32_v_f32m8( dst + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vl );
		v = __riscv_vfmul_vf_f32m8( v, constant, vl );
		__riscv_vse32_v_f32m8( dst + i, v, vl );
	}
}

void VPCALL idSIMD_RVV::Mul( float *dst, const float *src0, const float *src1, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vlmax );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vlmax );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfmul_vv_f32m8( v0, v1, vlmax ), vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vl );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vl );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfmul_vv_f32m8( v0, v1, vl ), vl );
	}
}

void VPCALL idSIMD_RVV::MulAdd( float *dst, const float constant, const float *src, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vlmax );
		vfloat32m8_t s = __riscv_vle32_v_f32m8( src + i, vlmax );
		d = __riscv_vfmacc_vf_f32m8( d, constant, s, vlmax );
		__riscv_vse32_v_f32m8( dst + i, d, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vl );
		vfloat32m8_t s = __riscv_vle32_v_f32m8( src + i, vl );
		d = __riscv_vfmacc_vf_f32m8( d, constant, s, vl );
		__riscv_vse32_v_f32m8( dst + i, d, vl );
	}
}

void VPCALL idSIMD_RVV::MulAdd( float *dst, const float *src0, const float *src1, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vlmax );
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vlmax );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vlmax );
		d = __riscv_vfmacc_vv_f32m8( d, v0, v1, vlmax );
		__riscv_vse32_v_f32m8( dst + i, d, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vl );
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vl );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vl );
		d = __riscv_vfmacc_vv_f32m8( d, v0, v1, vl );
		__riscv_vse32_v_f32m8( dst + i, d, vl );
	}
}

void VPCALL idSIMD_RVV::MulSub( float *dst, const float constant, const float *src, const int count ) {
	const float neg_c = -constant;
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vlmax );
		vfloat32m8_t s = __riscv_vle32_v_f32m8( src + i, vlmax );
		d = __riscv_vfmacc_vf_f32m8( d, neg_c, s, vlmax );
		__riscv_vse32_v_f32m8( dst + i, d, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vl );
		vfloat32m8_t s = __riscv_vle32_v_f32m8( src + i, vl );
		d = __riscv_vfmacc_vf_f32m8( d, neg_c, s, vl );
		__riscv_vse32_v_f32m8( dst + i, d, vl );
	}
}

void VPCALL idSIMD_RVV::MulSub( float *dst, const float *src0, const float *src1, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vlmax );
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vlmax );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vlmax );
		d = __riscv_vfnmsac_vv_f32m8( d, v0, v1, vlmax );
		__riscv_vse32_v_f32m8( dst + i, d, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vl );
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vl );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vl );
		d = __riscv_vfnmsac_vv_f32m8( d, v0, v1, vl );
		__riscv_vse32_v_f32m8( dst + i, d, vl );
	}
}

void VPCALL idSIMD_RVV::Div( float *dst, const float constant, const float *divisor, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t d = __riscv_vle32_v_f32m8( divisor + i, vlmax );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfrdiv_vf_f32m8( d, constant, vlmax ), vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t d = __riscv_vle32_v_f32m8( divisor + i, vl );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfrdiv_vf_f32m8( d, constant, vl ), vl );
	}
}

void VPCALL idSIMD_RVV::Div( float *dst, const float *src0, const float *src1, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vlmax );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vlmax );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfdiv_vv_f32m8( v0, v1, vlmax ), vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v0 = __riscv_vle32_v_f32m8( src0 + i, vl );
		vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vl );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfdiv_vv_f32m8( v0, v1, vl ), vl );
	}
}

static ID_INLINE float RVV_DotScalarUnrolled( const float *src1, const float *src2, const int count ) {
	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	int i = 0;
	// Prevent GCC auto-vectorization from turning this small-N scalar path into
	// vlseg4 + 4x vfredosum (which regresses 12-col MatX_MultiplyVecX to 0.54x).
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
	for ( ; i <= count - 4; i += 4 ) {
		s0 += src1[i + 0] * src2[i + 0];
		s1 += src1[i + 1] * src2[i + 1];
		s2 += src1[i + 2] * src2[i + 2];
		s3 += src1[i + 3] * src2[i + 3];
	}
	float sum = ( s0 + s1 ) + ( s2 + s3 );
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
	for ( ; i < count; i++ ) {
		sum += src1[i] * src2[i];
	}
	return sum;
}

static ID_INLINE float RVV_ReduceSumM1( vfloat32m1_t v, const size_t vlmax1 ) {
	if ( vlmax1 <= 64u ) {
		float tmp[64];
		__riscv_vse32_v_f32m1( tmp, v, vlmax1 );
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		size_t k = 0;
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
		for ( ; k + 4u <= vlmax1; k += 4u ) {
			s0 += tmp[k + 0];
			s1 += tmp[k + 1];
			s2 += tmp[k + 2];
			s3 += tmp[k + 3];
		}
		float sum = ( s0 + s1 ) + ( s2 + s3 );
		for ( ; k < vlmax1; k++ ) {
			sum += tmp[k];
		}
		return sum;
	}
	vfloat32m1_t acc = __riscv_vfmv_s_f_f32m1( 0.0f, 1 );
	return __riscv_vfmv_f_s_f32m1_f32( __riscv_vfredusum_vs_f32m1_f32m1( v, acc, vlmax1 ) );
}

static ID_INLINE float RVV_ReduceSumM4( vfloat32m4_t v ) {
	const size_t vl2 = __riscv_vsetvlmax_e32m2();
	const size_t vl1 = __riscv_vsetvlmax_e32m1();
	vfloat32m2_t s2 = __riscv_vfadd_vv_f32m2(
		__riscv_vget_v_f32m4_f32m2( v, 0 ),
		__riscv_vget_v_f32m4_f32m2( v, 1 ), vl2 );
	vfloat32m1_t s1 = __riscv_vfadd_vv_f32m1(
		__riscv_vget_v_f32m2_f32m1( s2, 0 ),
		__riscv_vget_v_f32m2_f32m1( s2, 1 ), vl1 );
	return RVV_ReduceSumM1( s1, vl1 );
}

static ID_INLINE float RVV_ReduceSumM8( vfloat32m8_t v ) {
	const size_t vl4 = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t s4 = __riscv_vfadd_vv_f32m4(
		__riscv_vget_v_f32m8_f32m4( v, 0 ),
		__riscv_vget_v_f32m8_f32m4( v, 1 ), vl4 );
	return RVV_ReduceSumM4( s4 );
}

static ID_INLINE float RVV_DotF32( const float *src1, const float *src2, const int count ) {
	if ( count <= 0 ) {
		return 0.0f;
	}
	// Below 24 elements, 4-way unrolled scalar avoids vector setup overhead.
	if ( count < 24 ) {
		return RVV_DotScalarUnrolled( src1, src2, count );
	}
	const size_t vlmax8 = __riscv_vsetvlmax_e32m8();
	const size_t vlmax4 = __riscv_vsetvlmax_e32m4();
	int i = 0;
	float tailSum = 0.0f;
	if ( count >= (int)vlmax8 ) {
		vfloat32m8_t vacc = __riscv_vfmul_vv_f32m8( __riscv_vle32_v_f32m8( src1, vlmax8 ), __riscv_vle32_v_f32m8( src2, vlmax8 ), vlmax8 );
		i = (int)vlmax8;
		for ( ; count - i >= (int)vlmax8; i += (int)vlmax8 ) {
			vfloat32m8_t v1 = __riscv_vle32_v_f32m8( src1 + i, vlmax8 );
			vfloat32m8_t v2 = __riscv_vle32_v_f32m8( src2 + i, vlmax8 );
			vacc = __riscv_vfmacc_vv_f32m8( vacc, v1, v2, vlmax8 );
		}
		tailSum = RVV_ReduceSumM8( vacc );
	}
	if ( count - i >= (int)vlmax4 ) {
		vfloat32m4_t vacc4 = __riscv_vfmul_vv_f32m4( __riscv_vle32_v_f32m4( src1 + i, vlmax4 ), __riscv_vle32_v_f32m4( src2 + i, vlmax4 ), vlmax4 );
		i += (int)vlmax4;
		for ( ; count - i >= (int)vlmax4; i += (int)vlmax4 ) {
			vfloat32m4_t v1 = __riscv_vle32_v_f32m4( src1 + i, vlmax4 );
			vfloat32m4_t v2 = __riscv_vle32_v_f32m4( src2 + i, vlmax4 );
			vacc4 = __riscv_vfmacc_vv_f32m4( vacc4, v1, v2, vlmax4 );
		}
		tailSum += RVV_ReduceSumM4( vacc4 );
	}
	if ( i < count ) {
		tailSum += RVV_DotScalarUnrolled( src1 + i, src2 + i, count - i );
	}
	return tailSum;
}

void VPCALL idSIMD_RVV::Dot( float &dot, const float *src1, const float *src2, const int count ) {
	dot = RVV_DotF32( src1, src2, count );
}

void VPCALL idSIMD_RVV::Dot( float *dst, const idVec3 &constant, const idVec3 *src, const int count ) {
	const float *c = constant.ToFloatPtr();
	const float c0 = c[0], c1 = c[1], c2 = c[2];
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m2x3_t xyz = __riscv_vlseg3e32_v_f32m2x3( src[i].ToFloatPtr(), vlmax );
		vfloat32m2_t x = __riscv_vget_v_f32m2x3_f32m2( xyz, 0 );
		vfloat32m2_t y = __riscv_vget_v_f32m2x3_f32m2( xyz, 1 );
		vfloat32m2_t z = __riscv_vget_v_f32m2x3_f32m2( xyz, 2 );
		vfloat32m2_t r = __riscv_vfmul_vf_f32m2( x, c0, vlmax );
		r = __riscv_vfmacc_vf_f32m2( r, c1, y, vlmax );
		r = __riscv_vfmacc_vf_f32m2( r, c2, z, vlmax );
		__riscv_vse32_v_f32m2( dst + i, r, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m2( count - i );
		vfloat32m2x3_t xyz = __riscv_vlseg3e32_v_f32m2x3( src[i].ToFloatPtr(), vl );
		vfloat32m2_t x = __riscv_vget_v_f32m2x3_f32m2( xyz, 0 );
		vfloat32m2_t y = __riscv_vget_v_f32m2x3_f32m2( xyz, 1 );
		vfloat32m2_t z = __riscv_vget_v_f32m2x3_f32m2( xyz, 2 );
		vfloat32m2_t r = __riscv_vfmul_vf_f32m2( x, c0, vl );
		r = __riscv_vfmacc_vf_f32m2( r, c1, y, vl );
		r = __riscv_vfmacc_vf_f32m2( r, c2, z, vl );
		__riscv_vse32_v_f32m2( dst + i, r, vl );
	}
}

void VPCALL idSIMD_RVV::Dot( float *dst, const idPlane &constant, const idVec3 *src, const int count ) {
	const float *c = constant.ToFloatPtr();
	const float c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m2x3_t xyz = __riscv_vlseg3e32_v_f32m2x3( src[i].ToFloatPtr(), vlmax );
		vfloat32m2_t x = __riscv_vget_v_f32m2x3_f32m2( xyz, 0 );
		vfloat32m2_t y = __riscv_vget_v_f32m2x3_f32m2( xyz, 1 );
		vfloat32m2_t z = __riscv_vget_v_f32m2x3_f32m2( xyz, 2 );
		vfloat32m2_t r = __riscv_vfmul_vf_f32m2( x, c0, vlmax );
		r = __riscv_vfmacc_vf_f32m2( r, c1, y, vlmax );
		r = __riscv_vfmacc_vf_f32m2( r, c2, z, vlmax );
		r = __riscv_vfadd_vf_f32m2( r, c3, vlmax );
		__riscv_vse32_v_f32m2( dst + i, r, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m2( count - i );
		vfloat32m2x3_t xyz = __riscv_vlseg3e32_v_f32m2x3( src[i].ToFloatPtr(), vl );
		vfloat32m2_t x = __riscv_vget_v_f32m2x3_f32m2( xyz, 0 );
		vfloat32m2_t y = __riscv_vget_v_f32m2x3_f32m2( xyz, 1 );
		vfloat32m2_t z = __riscv_vget_v_f32m2x3_f32m2( xyz, 2 );
		vfloat32m2_t r = __riscv_vfmul_vf_f32m2( x, c0, vl );
		r = __riscv_vfmacc_vf_f32m2( r, c1, y, vl );
		r = __riscv_vfmacc_vf_f32m2( r, c2, z, vl );
		r = __riscv_vfadd_vf_f32m2( r, c3, vl );
		__riscv_vse32_v_f32m2( dst + i, r, vl );
	}
}

void VPCALL idSIMD_RVV::Dot( float *dst, const idPlane &constant, const idPlane *src, const int count ) {
	const float *c = constant.ToFloatPtr();
	const float c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m2x4_t xyzw = __riscv_vlseg4e32_v_f32m2x4( src[i].ToFloatPtr(), vlmax );
		vfloat32m2_t x = __riscv_vget_v_f32m2x4_f32m2( xyzw, 0 );
		vfloat32m2_t y = __riscv_vget_v_f32m2x4_f32m2( xyzw, 1 );
		vfloat32m2_t z = __riscv_vget_v_f32m2x4_f32m2( xyzw, 2 );
		vfloat32m2_t w = __riscv_vget_v_f32m2x4_f32m2( xyzw, 3 );
		vfloat32m2_t r = __riscv_vfmul_vf_f32m2( x, c0, vlmax );
		r = __riscv_vfmacc_vf_f32m2( r, c1, y, vlmax );
		r = __riscv_vfmacc_vf_f32m2( r, c2, z, vlmax );
		r = __riscv_vfmacc_vf_f32m2( r, c3, w, vlmax );
		__riscv_vse32_v_f32m2( dst + i, r, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m2( count - i );
		vfloat32m2x4_t xyzw = __riscv_vlseg4e32_v_f32m2x4( src[i].ToFloatPtr(), vl );
		vfloat32m2_t x = __riscv_vget_v_f32m2x4_f32m2( xyzw, 0 );
		vfloat32m2_t y = __riscv_vget_v_f32m2x4_f32m2( xyzw, 1 );
		vfloat32m2_t z = __riscv_vget_v_f32m2x4_f32m2( xyzw, 2 );
		vfloat32m2_t w = __riscv_vget_v_f32m2x4_f32m2( xyzw, 3 );
		vfloat32m2_t r = __riscv_vfmul_vf_f32m2( x, c0, vl );
		r = __riscv_vfmacc_vf_f32m2( r, c1, y, vl );
		r = __riscv_vfmacc_vf_f32m2( r, c2, z, vl );
		r = __riscv_vfmacc_vf_f32m2( r, c3, w, vl );
		__riscv_vse32_v_f32m2( dst + i, r, vl );
	}
}

void VPCALL idSIMD_RVV::Dot( float *dst, const idPlane &constant, const idDrawVert *src, const int count ) {
	const float *c = constant.ToFloatPtr();
	const float c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
	const ptrdiff_t stride = (ptrdiff_t)sizeof( idDrawVert );
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		const idDrawVert *s = src + i;
		vfloat32m8_t x = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 0 ), stride, vlmax );
		vfloat32m8_t y = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 1 ), stride, vlmax );
		vfloat32m8_t z = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 2 ), stride, vlmax );
		vfloat32m8_t r = __riscv_vfmul_vf_f32m8( x, c0, vlmax );
		r = __riscv_vfmacc_vf_f32m8( r, c1, y, vlmax );
		r = __riscv_vfmacc_vf_f32m8( r, c2, z, vlmax );
		r = __riscv_vfadd_vf_f32m8( r, c3, vlmax );
		__riscv_vse32_v_f32m8( dst + i, r, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		const idDrawVert *s = src + i;
		vfloat32m8_t x = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 0 ), stride, vl );
		vfloat32m8_t y = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 1 ), stride, vl );
		vfloat32m8_t z = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 2 ), stride, vl );
		vfloat32m8_t r = __riscv_vfmul_vf_f32m8( x, c0, vl );
		r = __riscv_vfmacc_vf_f32m8( r, c1, y, vl );
		r = __riscv_vfmacc_vf_f32m8( r, c2, z, vl );
		r = __riscv_vfadd_vf_f32m8( r, c3, vl );
		__riscv_vse32_v_f32m8( dst + i, r, vl );
	}
}

void VPCALL idSIMD_RVV::Dot( float *dst, const idVec3 &constant, const idPlane *src, const int count ) {
	const float *c = constant.ToFloatPtr();
	const float c0 = c[0], c1 = c[1], c2 = c[2];
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m2x4_t xyzw = __riscv_vlseg4e32_v_f32m2x4( src[i].ToFloatPtr(), vlmax );
		vfloat32m2_t x = __riscv_vget_v_f32m2x4_f32m2( xyzw, 0 );
		vfloat32m2_t y = __riscv_vget_v_f32m2x4_f32m2( xyzw, 1 );
		vfloat32m2_t z = __riscv_vget_v_f32m2x4_f32m2( xyzw, 2 );
		vfloat32m2_t w = __riscv_vget_v_f32m2x4_f32m2( xyzw, 3 );
		vfloat32m2_t r = __riscv_vfmul_vf_f32m2( x, c0, vlmax );
		r = __riscv_vfmacc_vf_f32m2( r, c1, y, vlmax );
		r = __riscv_vfmacc_vf_f32m2( r, c2, z, vlmax );
		r = __riscv_vfadd_vv_f32m2( r, w, vlmax );
		__riscv_vse32_v_f32m2( dst + i, r, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m2( count - i );
		vfloat32m2x4_t xyzw = __riscv_vlseg4e32_v_f32m2x4( src[i].ToFloatPtr(), vl );
		vfloat32m2_t x = __riscv_vget_v_f32m2x4_f32m2( xyzw, 0 );
		vfloat32m2_t y = __riscv_vget_v_f32m2x4_f32m2( xyzw, 1 );
		vfloat32m2_t z = __riscv_vget_v_f32m2x4_f32m2( xyzw, 2 );
		vfloat32m2_t w = __riscv_vget_v_f32m2x4_f32m2( xyzw, 3 );
		vfloat32m2_t r = __riscv_vfmul_vf_f32m2( x, c0, vl );
		r = __riscv_vfmacc_vf_f32m2( r, c1, y, vl );
		r = __riscv_vfmacc_vf_f32m2( r, c2, z, vl );
		r = __riscv_vfadd_vv_f32m2( r, w, vl );
		__riscv_vse32_v_f32m2( dst + i, r, vl );
	}
}

void VPCALL idSIMD_RVV::Dot( float *dst, const idVec3 &constant, const idDrawVert *src, const int count ) {
	const float *c = constant.ToFloatPtr();
	const float c0 = c[0], c1 = c[1], c2 = c[2];
	const ptrdiff_t stride = (ptrdiff_t)sizeof( idDrawVert );
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		const idDrawVert *s = src + i;
		vfloat32m8_t x = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 0 ), stride, vlmax );
		vfloat32m8_t y = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 1 ), stride, vlmax );
		vfloat32m8_t z = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 2 ), stride, vlmax );
		vfloat32m8_t r = __riscv_vfmul_vf_f32m8( x, c0, vlmax );
		r = __riscv_vfmacc_vf_f32m8( r, c1, y, vlmax );
		r = __riscv_vfmacc_vf_f32m8( r, c2, z, vlmax );
		__riscv_vse32_v_f32m8( dst + i, r, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		const idDrawVert *s = src + i;
		vfloat32m8_t x = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 0 ), stride, vl );
		vfloat32m8_t y = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 1 ), stride, vl );
		vfloat32m8_t z = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 2 ), stride, vl );
		vfloat32m8_t r = __riscv_vfmul_vf_f32m8( x, c0, vl );
		r = __riscv_vfmacc_vf_f32m8( r, c1, y, vl );
		r = __riscv_vfmacc_vf_f32m8( r, c2, z, vl );
		__riscv_vse32_v_f32m8( dst + i, r, vl );
	}
}

void VPCALL idSIMD_RVV::Dot( float *dst, const idVec3 *src0, const idVec3 *src1, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m2x3_t a = __riscv_vlseg3e32_v_f32m2x3( src0[i].ToFloatPtr(), vlmax );
		vfloat32m2x3_t b = __riscv_vlseg3e32_v_f32m2x3( src1[i].ToFloatPtr(), vlmax );
		vfloat32m2_t r = __riscv_vfmul_vv_f32m2( __riscv_vget_v_f32m2x3_f32m2( a, 0 ), __riscv_vget_v_f32m2x3_f32m2( b, 0 ), vlmax );
		r = __riscv_vfmacc_vv_f32m2( r, __riscv_vget_v_f32m2x3_f32m2( a, 1 ), __riscv_vget_v_f32m2x3_f32m2( b, 1 ), vlmax );
		r = __riscv_vfmacc_vv_f32m2( r, __riscv_vget_v_f32m2x3_f32m2( a, 2 ), __riscv_vget_v_f32m2x3_f32m2( b, 2 ), vlmax );
		__riscv_vse32_v_f32m2( dst + i, r, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m2( count - i );
		vfloat32m2x3_t a = __riscv_vlseg3e32_v_f32m2x3( src0[i].ToFloatPtr(), vl );
		vfloat32m2x3_t b = __riscv_vlseg3e32_v_f32m2x3( src1[i].ToFloatPtr(), vl );
		vfloat32m2_t r = __riscv_vfmul_vv_f32m2( __riscv_vget_v_f32m2x3_f32m2( a, 0 ), __riscv_vget_v_f32m2x3_f32m2( b, 0 ), vl );
		r = __riscv_vfmacc_vv_f32m2( r, __riscv_vget_v_f32m2x3_f32m2( a, 1 ), __riscv_vget_v_f32m2x3_f32m2( b, 1 ), vl );
		r = __riscv_vfmacc_vv_f32m2( r, __riscv_vget_v_f32m2x3_f32m2( a, 2 ), __riscv_vget_v_f32m2x3_f32m2( b, 2 ), vl );
		__riscv_vse32_v_f32m2( dst + i, r, vl );
	}
}

static ID_INLINE void RVV_ReduceMinMaxM1( vfloat32m1_t vmin, vfloat32m1_t vmax, float &outMin, float &outMax ) {
	const size_t vl1 = __riscv_vsetvlmax_e32m1();
	if ( vl1 <= 64u ) {
		float bmin[64], bmax[64];
		__riscv_vse32_v_f32m1( bmin, vmin, vl1 );
		__riscv_vse32_v_f32m1( bmax, vmax, vl1 );
		float mn = bmin[0], mx = bmax[0];
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
		for ( size_t k = 1u; k < vl1; k++ ) {
			if ( bmin[k] < mn ) mn = bmin[k];
			if ( bmax[k] > mx ) mx = bmax[k];
		}
		outMin = mn;
		outMax = mx;
		return;
	}
	vfloat32m1_t vpinf = __riscv_vfmv_s_f_f32m1( __builtin_inff(), 1 );
	vfloat32m1_t vninf = __riscv_vfmv_s_f_f32m1( -__builtin_inff(), 1 );
	outMin = __riscv_vfmv_f_s_f32m1_f32( __riscv_vfredmin_vs_f32m1_f32m1( vmin, vpinf, vl1 ) );
	outMax = __riscv_vfmv_f_s_f32m1_f32( __riscv_vfredmax_vs_f32m1_f32m1( vmax, vninf, vl1 ) );
}

static ID_INLINE void RVV_ReduceMinMaxM2( vfloat32m2_t vmin, vfloat32m2_t vmax, float &outMin, float &outMax ) {
	const size_t vl1 = __riscv_vsetvlmax_e32m1();
	vfloat32m1_t mn1 = __riscv_vfmin_vv_f32m1( __riscv_vget_v_f32m2_f32m1( vmin, 0 ), __riscv_vget_v_f32m2_f32m1( vmin, 1 ), vl1 );
	vfloat32m1_t mx1 = __riscv_vfmax_vv_f32m1( __riscv_vget_v_f32m2_f32m1( vmax, 0 ), __riscv_vget_v_f32m2_f32m1( vmax, 1 ), vl1 );
	RVV_ReduceMinMaxM1( mn1, mx1, outMin, outMax );
}

static ID_INLINE void RVV_ReduceMinMaxM4( vfloat32m4_t vmin, vfloat32m4_t vmax, float &outMin, float &outMax ) {
	const size_t vl2 = __riscv_vsetvlmax_e32m2();
	vfloat32m2_t mn2 = __riscv_vfmin_vv_f32m2( __riscv_vget_v_f32m4_f32m2( vmin, 0 ), __riscv_vget_v_f32m4_f32m2( vmin, 1 ), vl2 );
	vfloat32m2_t mx2 = __riscv_vfmax_vv_f32m2( __riscv_vget_v_f32m4_f32m2( vmax, 0 ), __riscv_vget_v_f32m4_f32m2( vmax, 1 ), vl2 );
	RVV_ReduceMinMaxM2( mn2, mx2, outMin, outMax );
}

static ID_INLINE void RVV_ReduceMinMaxM8( vfloat32m8_t vmin, vfloat32m8_t vmax, float &outMin, float &outMax ) {
	const size_t vl4 = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t mn4 = __riscv_vfmin_vv_f32m4( __riscv_vget_v_f32m8_f32m4( vmin, 0 ), __riscv_vget_v_f32m8_f32m4( vmin, 1 ), vl4 );
	vfloat32m4_t mx4 = __riscv_vfmax_vv_f32m4( __riscv_vget_v_f32m8_f32m4( vmax, 0 ), __riscv_vget_v_f32m8_f32m4( vmax, 1 ), vl4 );
	RVV_ReduceMinMaxM4( mn4, mx4, outMin, outMax );
}

void VPCALL idSIMD_RVV::MinMax( float &min, float &max, const float *src, const int count ) {
	const float pinf = __builtin_inff();
	const float ninf = -__builtin_inff();
	if ( count <= 0 ) {
		min = pinf;
		max = ninf;
		return;
	}
	if ( count <= 8 ) {
		float mn = src[0], mx = src[0];
		for ( int i = 1; i < count; i++ ) {
			float v = src[i];
			if ( v < mn ) mn = v;
			if ( v > mx ) mx = v;
		}
		min = mn;
		max = mx;
		return;
	}
	size_t vlmax = __riscv_vsetvlmax_e32m8();
	vfloat32m8_t vmin = __riscv_vfmv_v_f_f32m8( pinf, vlmax );
	vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8( ninf, vlmax );
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vlmax );
		vmin = __riscv_vfmin_vv_f32m8( vmin, v, vlmax );
		vmax = __riscv_vfmax_vv_f32m8( vmax, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vl );
		vmin = __riscv_vfmin_vv_f32m8_tu( vmin, vmin, v, vl );
		vmax = __riscv_vfmax_vv_f32m8_tu( vmax, vmax, v, vl );
	}
	RVV_ReduceMinMaxM8( vmin, vmax, min, max );
}

void VPCALL idSIMD_RVV::MinMax( idVec2 &min, idVec2 &max, const idVec2 *src, const int count ) {
	const float pinf = __builtin_inff();
	const float ninf = -__builtin_inff();
	if ( count <= 0 ) {
		min[0] = min[1] = pinf;
		max[0] = max[1] = ninf;
		return;
	}
	if ( count <= 4 ) {
		float mn0 = src[0][0], mx0 = mn0, mn1 = src[0][1], mx1 = mn1;
		for ( int i = 1; i < count; i++ ) {
			float x = src[i][0], y = src[i][1];
			if ( x < mn0 ) mn0 = x;
			if ( x > mx0 ) mx0 = x;
			if ( y < mn1 ) mn1 = y;
			if ( y > mx1 ) mx1 = y;
		}
		min[0] = mn0; max[0] = mx0;
		min[1] = mn1; max[1] = mx1;
		return;
	}
	size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t mn0 = __riscv_vfmv_v_f_f32m4( pinf, vlmax );
	vfloat32m4_t mx0 = __riscv_vfmv_v_f_f32m4( ninf, vlmax );
	vfloat32m4_t mn1 = mn0, mx1 = mx0;
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m4x2_t xy = __riscv_vlseg2e32_v_f32m4x2( src[i].ToFloatPtr(), vlmax );
		vfloat32m4_t x = __riscv_vget_v_f32m4x2_f32m4( xy, 0 );
		vfloat32m4_t y = __riscv_vget_v_f32m4x2_f32m4( xy, 1 );
		mn0 = __riscv_vfmin_vv_f32m4( mn0, x, vlmax );
		mx0 = __riscv_vfmax_vv_f32m4( mx0, x, vlmax );
		mn1 = __riscv_vfmin_vv_f32m4( mn1, y, vlmax );
		mx1 = __riscv_vfmax_vv_f32m4( mx1, y, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m4( count - i );
		vfloat32m4x2_t xy = __riscv_vlseg2e32_v_f32m4x2( src[i].ToFloatPtr(), vl );
		vfloat32m4_t x = __riscv_vget_v_f32m4x2_f32m4( xy, 0 );
		vfloat32m4_t y = __riscv_vget_v_f32m4x2_f32m4( xy, 1 );
		mn0 = __riscv_vfmin_vv_f32m4_tu( mn0, mn0, x, vl );
		mx0 = __riscv_vfmax_vv_f32m4_tu( mx0, mx0, x, vl );
		mn1 = __riscv_vfmin_vv_f32m4_tu( mn1, mn1, y, vl );
		mx1 = __riscv_vfmax_vv_f32m4_tu( mx1, mx1, y, vl );
	}
	RVV_ReduceMinMaxM4( mn0, mx0, min[0], max[0] );
	RVV_ReduceMinMaxM4( mn1, mx1, min[1], max[1] );
}

void VPCALL idSIMD_RVV::MinMax( idVec3 &min, idVec3 &max, const idVec3 *src, const int count ) {
	const float pinf = __builtin_inff();
	const float ninf = -__builtin_inff();
	if ( count <= 0 ) {
		min[0] = min[1] = min[2] = pinf;
		max[0] = max[1] = max[2] = ninf;
		return;
	}
	if ( count <= 4 ) {
		float mn0 = src[0][0], mx0 = mn0, mn1 = src[0][1], mx1 = mn1, mn2 = src[0][2], mx2 = mn2;
		for ( int i = 1; i < count; i++ ) {
			float x = src[i][0], y = src[i][1], z = src[i][2];
			if ( x < mn0 ) mn0 = x;
			if ( x > mx0 ) mx0 = x;
			if ( y < mn1 ) mn1 = y;
			if ( y > mx1 ) mx1 = y;
			if ( z < mn2 ) mn2 = z;
			if ( z > mx2 ) mx2 = z;
		}
		min[0] = mn0; max[0] = mx0;
		min[1] = mn1; max[1] = mx1;
		min[2] = mn2; max[2] = mx2;
		return;
	}
	size_t vlmax = __riscv_vsetvlmax_e32m2();
	vfloat32m2_t mn0 = __riscv_vfmv_v_f_f32m2( pinf, vlmax );
	vfloat32m2_t mx0 = __riscv_vfmv_v_f_f32m2( ninf, vlmax );
	vfloat32m2_t mn1 = mn0, mx1 = mx0;
	vfloat32m2_t mn2 = mn0, mx2 = mx0;
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m2x3_t xyz = __riscv_vlseg3e32_v_f32m2x3( src[i].ToFloatPtr(), vlmax );
		vfloat32m2_t x = __riscv_vget_v_f32m2x3_f32m2( xyz, 0 );
		vfloat32m2_t y = __riscv_vget_v_f32m2x3_f32m2( xyz, 1 );
		vfloat32m2_t z = __riscv_vget_v_f32m2x3_f32m2( xyz, 2 );
		mn0 = __riscv_vfmin_vv_f32m2( mn0, x, vlmax );
		mx0 = __riscv_vfmax_vv_f32m2( mx0, x, vlmax );
		mn1 = __riscv_vfmin_vv_f32m2( mn1, y, vlmax );
		mx1 = __riscv_vfmax_vv_f32m2( mx1, y, vlmax );
		mn2 = __riscv_vfmin_vv_f32m2( mn2, z, vlmax );
		mx2 = __riscv_vfmax_vv_f32m2( mx2, z, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m2( count - i );
		vfloat32m2x3_t xyz = __riscv_vlseg3e32_v_f32m2x3( src[i].ToFloatPtr(), vl );
		vfloat32m2_t x = __riscv_vget_v_f32m2x3_f32m2( xyz, 0 );
		vfloat32m2_t y = __riscv_vget_v_f32m2x3_f32m2( xyz, 1 );
		vfloat32m2_t z = __riscv_vget_v_f32m2x3_f32m2( xyz, 2 );
		mn0 = __riscv_vfmin_vv_f32m2_tu( mn0, mn0, x, vl );
		mx0 = __riscv_vfmax_vv_f32m2_tu( mx0, mx0, x, vl );
		mn1 = __riscv_vfmin_vv_f32m2_tu( mn1, mn1, y, vl );
		mx1 = __riscv_vfmax_vv_f32m2_tu( mx1, mx1, y, vl );
		mn2 = __riscv_vfmin_vv_f32m2_tu( mn2, mn2, z, vl );
		mx2 = __riscv_vfmax_vv_f32m2_tu( mx2, mx2, z, vl );
	}
	RVV_ReduceMinMaxM2( mn0, mx0, min[0], max[0] );
	RVV_ReduceMinMaxM2( mn1, mx1, min[1], max[1] );
	RVV_ReduceMinMaxM2( mn2, mx2, min[2], max[2] );
}

void VPCALL idSIMD_RVV::MinMax( idVec3 &min, idVec3 &max, const idDrawVert *src, const int count ) {
	const float pinf = __builtin_inff();
	const float ninf = -__builtin_inff();
	if ( count <= 0 ) {
		min[0] = min[1] = min[2] = pinf;
		max[0] = max[1] = max[2] = ninf;
		return;
	}
	if ( count <= 4 ) {
		float mn0 = src[0].xyz[0], mx0 = mn0, mn1 = src[0].xyz[1], mx1 = mn1, mn2 = src[0].xyz[2], mx2 = mn2;
		for ( int i = 1; i < count; i++ ) {
			float x = src[i].xyz[0], y = src[i].xyz[1], z = src[i].xyz[2];
			if ( x < mn0 ) mn0 = x;
			if ( x > mx0 ) mx0 = x;
			if ( y < mn1 ) mn1 = y;
			if ( y > mx1 ) mx1 = y;
			if ( z < mn2 ) mn2 = z;
			if ( z > mx2 ) mx2 = z;
		}
		min[0] = mn0; max[0] = mx0;
		min[1] = mn1; max[1] = mx1;
		min[2] = mn2; max[2] = mx2;
		return;
	}
	const ptrdiff_t stride = (ptrdiff_t)sizeof( idDrawVert );
	size_t vlmax = __riscv_vsetvlmax_e32m2();
	vfloat32m2_t mn0 = __riscv_vfmv_v_f_f32m2( pinf, vlmax );
	vfloat32m2_t mx0 = __riscv_vfmv_v_f_f32m2( ninf, vlmax );
	vfloat32m2_t mn1 = mn0, mx1 = mx0;
	vfloat32m2_t mn2 = mn0, mx2 = mx0;
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		const idDrawVert *s = src + i;
		vfloat32m2_t x = __riscv_vlse32_v_f32m2( RVV_DrawVertXYZPtr( s, 0 ), stride, vlmax );
		vfloat32m2_t y = __riscv_vlse32_v_f32m2( RVV_DrawVertXYZPtr( s, 1 ), stride, vlmax );
		vfloat32m2_t z = __riscv_vlse32_v_f32m2( RVV_DrawVertXYZPtr( s, 2 ), stride, vlmax );
		mn0 = __riscv_vfmin_vv_f32m2( mn0, x, vlmax );
		mx0 = __riscv_vfmax_vv_f32m2( mx0, x, vlmax );
		mn1 = __riscv_vfmin_vv_f32m2( mn1, y, vlmax );
		mx1 = __riscv_vfmax_vv_f32m2( mx1, y, vlmax );
		mn2 = __riscv_vfmin_vv_f32m2( mn2, z, vlmax );
		mx2 = __riscv_vfmax_vv_f32m2( mx2, z, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m2( count - i );
		const idDrawVert *s = src + i;
		vfloat32m2_t x = __riscv_vlse32_v_f32m2( RVV_DrawVertXYZPtr( s, 0 ), stride, vl );
		vfloat32m2_t y = __riscv_vlse32_v_f32m2( RVV_DrawVertXYZPtr( s, 1 ), stride, vl );
		vfloat32m2_t z = __riscv_vlse32_v_f32m2( RVV_DrawVertXYZPtr( s, 2 ), stride, vl );
		mn0 = __riscv_vfmin_vv_f32m2_tu( mn0, mn0, x, vl );
		mx0 = __riscv_vfmax_vv_f32m2_tu( mx0, mx0, x, vl );
		mn1 = __riscv_vfmin_vv_f32m2_tu( mn1, mn1, y, vl );
		mx1 = __riscv_vfmax_vv_f32m2_tu( mx1, mx1, y, vl );
		mn2 = __riscv_vfmin_vv_f32m2_tu( mn2, mn2, z, vl );
		mx2 = __riscv_vfmax_vv_f32m2_tu( mx2, mx2, z, vl );
	}
	RVV_ReduceMinMaxM2( mn0, mx0, min[0], max[0] );
	RVV_ReduceMinMaxM2( mn1, mx1, min[1], max[1] );
	RVV_ReduceMinMaxM2( mn2, mx2, min[2], max[2] );
}

void VPCALL idSIMD_RVV::MinMax( idVec3 &min, idVec3 &max, const idDrawVert *src, const int *indexes, const int count ) {
	const float pinf = __builtin_inff();
	const float ninf = -__builtin_inff();
	if ( count <= 0 ) {
		min[0] = min[1] = min[2] = pinf;
		max[0] = max[1] = max[2] = ninf;
		return;
	}
	if ( count <= 4 ) {
		const idVec3 &v0 = src[indexes[0]].xyz;
		float mn0 = v0[0], mx0 = mn0, mn1 = v0[1], mx1 = mn1, mn2 = v0[2], mx2 = mn2;
		for ( int i = 1; i < count; i++ ) {
			const idVec3 &v = src[indexes[i]].xyz;
			if ( v[0] < mn0 ) mn0 = v[0];
			if ( v[0] > mx0 ) mx0 = v[0];
			if ( v[1] < mn1 ) mn1 = v[1];
			if ( v[1] > mx1 ) mx1 = v[1];
			if ( v[2] < mn2 ) mn2 = v[2];
			if ( v[2] > mx2 ) mx2 = v[2];
		}
		min[0] = mn0; max[0] = mx0;
		min[1] = mn1; max[1] = mx1;
		min[2] = mn2; max[2] = mx2;
		return;
	}
	const ptrdiff_t stride = (ptrdiff_t)sizeof( idDrawVert );
	const float *base = (const float *)src;
	size_t vlmax = __riscv_vsetvlmax_e32m2();
	vfloat32m2_t mn0 = __riscv_vfmv_v_f_f32m2( pinf, vlmax );
	vfloat32m2_t mx0 = __riscv_vfmv_v_f_f32m2( ninf, vlmax );
	vfloat32m2_t mn1 = mn0, mx1 = mx0;
	vfloat32m2_t mn2 = mn0, mx2 = mx0;
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vuint32m2_t idx = __riscv_vle32_v_u32m2( (const uint32_t *)( indexes + i ), vlmax );
		vuint32m2_t byte_off = ( stride == 64 ) ? __riscv_vsll_vx_u32m2( idx, 6, vlmax )
		                                        : __riscv_vmul_vx_u32m2( idx, stride, vlmax );
		vfloat32m2_t x = __riscv_vluxei32_v_f32m2( base, byte_off, vlmax );
		vfloat32m2_t y = __riscv_vluxei32_v_f32m2( base + 1, byte_off, vlmax );
		vfloat32m2_t z = __riscv_vluxei32_v_f32m2( base + 2, byte_off, vlmax );
		mn0 = __riscv_vfmin_vv_f32m2( mn0, x, vlmax );
		mx0 = __riscv_vfmax_vv_f32m2( mx0, x, vlmax );
		mn1 = __riscv_vfmin_vv_f32m2( mn1, y, vlmax );
		mx1 = __riscv_vfmax_vv_f32m2( mx1, y, vlmax );
		mn2 = __riscv_vfmin_vv_f32m2( mn2, z, vlmax );
		mx2 = __riscv_vfmax_vv_f32m2( mx2, z, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m2( count - i );
		vuint32m2_t idx = __riscv_vle32_v_u32m2( (const uint32_t *)( indexes + i ), vl );
		vuint32m2_t byte_off = ( stride == 64 ) ? __riscv_vsll_vx_u32m2( idx, 6, vl )
		                                        : __riscv_vmul_vx_u32m2( idx, stride, vl );
		vfloat32m2_t x = __riscv_vluxei32_v_f32m2( base, byte_off, vl );
		vfloat32m2_t y = __riscv_vluxei32_v_f32m2( base + 1, byte_off, vl );
		vfloat32m2_t z = __riscv_vluxei32_v_f32m2( base + 2, byte_off, vl );
		mn0 = __riscv_vfmin_vv_f32m2_tu( mn0, mn0, x, vl );
		mx0 = __riscv_vfmax_vv_f32m2_tu( mx0, mx0, x, vl );
		mn1 = __riscv_vfmin_vv_f32m2_tu( mn1, mn1, y, vl );
		mx1 = __riscv_vfmax_vv_f32m2_tu( mx1, mx1, y, vl );
		mn2 = __riscv_vfmin_vv_f32m2_tu( mn2, mn2, z, vl );
		mx2 = __riscv_vfmax_vv_f32m2_tu( mx2, mx2, z, vl );
	}
	RVV_ReduceMinMaxM2( mn0, mx0, min[0], max[0] );
	RVV_ReduceMinMaxM2( mn1, mx1, min[1], max[1] );
	RVV_ReduceMinMaxM2( mn2, mx2, min[2], max[2] );
}

void VPCALL idSIMD_RVV::Clamp( float *dst, const float *src, const float min, const float max, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	vfloat32m8_t vmin = __riscv_vfmv_v_f_f32m8( min, vlmax );
	vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8( max, vlmax );
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vlmax );
		v = __riscv_vfmax_vv_f32m8( v, vmin, vlmax );
		v = __riscv_vfmin_vv_f32m8( v, vmax, vlmax );
		__riscv_vse32_v_f32m8( dst + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vl );
		v = __riscv_vfmax_vv_f32m8( v, vmin, vl );
		v = __riscv_vfmin_vv_f32m8( v, vmax, vl );
		__riscv_vse32_v_f32m8( dst + i, v, vl );
	}
}

void VPCALL idSIMD_RVV::ClampMin( float *dst, const float *src, const float min, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	vfloat32m8_t vmin = __riscv_vfmv_v_f_f32m8( min, vlmax );
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vlmax );
		v = __riscv_vfmax_vv_f32m8( v, vmin, vlmax );
		__riscv_vse32_v_f32m8( dst + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vl );
		v = __riscv_vfmax_vv_f32m8( v, vmin, vl );
		__riscv_vse32_v_f32m8( dst + i, v, vl );
	}
}

void VPCALL idSIMD_RVV::ClampMax( float *dst, const float *src, const float max, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8( max, vlmax );
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vlmax );
		v = __riscv_vfmin_vv_f32m8( v, vmax, vlmax );
		__riscv_vse32_v_f32m8( dst + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vl );
		v = __riscv_vfmin_vv_f32m8( v, vmax, vl );
		__riscv_vse32_v_f32m8( dst + i, v, vl );
	}
}

#define RVV_DEFINE_CMP( NAME, CMP_INTRINSIC ) \
void VPCALL idSIMD_RVV::NAME( byte *dst, const float *src0, const float constant, const int count ) { \
	const size_t vlmax = __riscv_vsetvlmax_e32m8(); \
	vuint8m2_t vZero = __riscv_vmv_v_x_u8m2( 0, vlmax ); \
	int i = 0; \
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) { \
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src0 + i, vlmax ); \
		vbool4_t mask = CMP_INTRINSIC( v, constant, vlmax ); \
		vuint8m2_t res = __riscv_vmerge_vxm_u8m2( vZero, 1, mask, vlmax ); \
		__riscv_vse8_v_u8m2( dst + i, res, vlmax ); \
	} \
	if ( i < count ) { \
		size_t vl = __riscv_vsetvl_e32m8( count - i ); \
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src0 + i, vl ); \
		vbool4_t mask = CMP_INTRINSIC( v, constant, vl ); \
		vuint8m2_t res = __riscv_vmerge_vxm_u8m2( vZero, 1, mask, vl ); \
		__riscv_vse8_v_u8m2( dst + i, res, vl ); \
	} \
} \
void VPCALL idSIMD_RVV::NAME( byte *dst, const byte bitNum, const float *src0, const float constant, const int count ) { \
	const uint8_t bitMask = (uint8_t)( 1u << bitNum ); \
	const size_t vlmax = __riscv_vsetvlmax_e32m8(); \
	int i = 0; \
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) { \
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src0 + i, vlmax ); \
		vbool4_t mask = CMP_INTRINSIC( v, constant, vlmax ); \
		vuint8m2_t existing = __riscv_vle8_v_u8m2( dst + i, vlmax ); \
		existing = __riscv_vor_vx_u8m2_mu( mask, existing, existing, bitMask, vlmax ); \
		__riscv_vse8_v_u8m2( dst + i, existing, vlmax ); \
	} \
	if ( i < count ) { \
		size_t vl = __riscv_vsetvl_e32m8( count - i ); \
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src0 + i, vl ); \
		vbool4_t mask = CMP_INTRINSIC( v, constant, vl ); \
		vuint8m2_t existing = __riscv_vle8_v_u8m2( dst + i, vl ); \
		existing = __riscv_vor_vx_u8m2_mu( mask, existing, existing, bitMask, vl ); \
		__riscv_vse8_v_u8m2( dst + i, existing, vl ); \
	} \
}

RVV_DEFINE_CMP( CmpGT, __riscv_vmfgt_vf_f32m8_b4 )
RVV_DEFINE_CMP( CmpGE, __riscv_vmfge_vf_f32m8_b4 )
RVV_DEFINE_CMP( CmpLT, __riscv_vmflt_vf_f32m8_b4 )
RVV_DEFINE_CMP( CmpLE, __riscv_vmfle_vf_f32m8_b4 )
#undef RVV_DEFINE_CMP

void VPCALL idSIMD_RVV::Memcpy( void *dst, const void *src, const int count ) {
	if ( count <= 0 ) {
		return;
	}
	byte *d = reinterpret_cast<byte *>( dst );
	const byte *s = reinterpret_cast<const byte *>( src );
	int i = 0;
	if ( ( ( (uintptr_t)d | (uintptr_t)s ) & 7u ) == 0u ) {
		const size_t vlmax64 = __riscv_vsetvlmax_e64m8();
		const int step = (int)( vlmax64 * 8u );
		for ( ; count - i >= step; i += step ) {
			vuint64m8_t v = __riscv_vle64_v_u64m8( reinterpret_cast<const uint64_t *>( s + i ), vlmax64 );
			__riscv_vse64_v_u64m8( reinterpret_cast<uint64_t *>( d + i ), v, vlmax64 );
		}
		const size_t vlmax64_1 = __riscv_vsetvlmax_e64m1();
		const int step1 = (int)( vlmax64_1 * 8u );
		for ( ; count - i >= step1; i += step1 ) {
			vuint64m1_t v = __riscv_vle64_v_u64m1( reinterpret_cast<const uint64_t *>( s + i ), vlmax64_1 );
			__riscv_vse64_v_u64m1( reinterpret_cast<uint64_t *>( d + i ), v, vlmax64_1 );
		}
		for ( ; count - i >= 8; i += 8 ) {
			*reinterpret_cast<uint64_t *>( d + i ) = *reinterpret_cast<const uint64_t *>( s + i );
		}
		for ( ; i < count; i++ ) {
			d[i] = s[i];
		}
		return;
	}
	if ( ( ( (uintptr_t)d | (uintptr_t)s ) & 3u ) == 0u ) {
		const size_t vlmax32 = __riscv_vsetvlmax_e32m8();
		const int step = (int)( vlmax32 * 4u );
		for ( ; count - i >= step; i += step ) {
			vuint32m8_t v = __riscv_vle32_v_u32m8( reinterpret_cast<const uint32_t *>( s + i ), vlmax32 );
			__riscv_vse32_v_u32m8( reinterpret_cast<uint32_t *>( d + i ), v, vlmax32 );
		}
		const size_t vlmax32_1 = __riscv_vsetvlmax_e32m1();
		const int step1 = (int)( vlmax32_1 * 4u );
		for ( ; count - i >= step1; i += step1 ) {
			vuint32m1_t v = __riscv_vle32_v_u32m1( reinterpret_cast<const uint32_t *>( s + i ), vlmax32_1 );
			__riscv_vse32_v_u32m1( reinterpret_cast<uint32_t *>( d + i ), v, vlmax32_1 );
		}
		for ( ; count - i >= 4; i += 4 ) {
			*reinterpret_cast<uint32_t *>( d + i ) = *reinterpret_cast<const uint32_t *>( s + i );
		}
		for ( ; i < count; i++ ) {
			d[i] = s[i];
		}
		return;
	}
	const size_t vlmax = __riscv_vsetvlmax_e8m8();
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vuint8m8_t v = __riscv_vle8_v_u8m8( s + i, vlmax );
		__riscv_vse8_v_u8m8( d + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e8m8( count - i );
		vuint8m8_t v = __riscv_vle8_v_u8m8( s + i, vl );
		__riscv_vse8_v_u8m8( d + i, v, vl );
	}
}

void VPCALL idSIMD_RVV::Memset( void *dst, const int val, const int count ) {
	if ( count <= 0 ) {
		return;
	}
	byte *d = reinterpret_cast<byte *>( dst );
	const uint8_t b = static_cast<uint8_t>( val );
	int i = 0;
	if ( ( (uintptr_t)d & 7u ) == 0u && count >= 32 ) {
		const uint64_t fill64 = 0x0101010101010101ULL * (uint64_t)b;
		const size_t vlmax64 = __riscv_vsetvlmax_e64m8();
		const int step = (int)( vlmax64 * 8u );
		if ( count >= step ) {
			vuint64m8_t v = __riscv_vmv_v_x_u64m8( fill64, vlmax64 );
			for ( ; count - i >= step; i += step ) {
				__riscv_vse64_v_u64m8( reinterpret_cast<uint64_t *>( d + i ), v, vlmax64 );
			}
		}
		const size_t vlmax64_1 = __riscv_vsetvlmax_e64m1();
		const int step1 = (int)( vlmax64_1 * 8u );
		if ( count - i >= step1 ) {
			vuint64m1_t v1 = __riscv_vmv_v_x_u64m1( fill64, vlmax64_1 );
			for ( ; count - i >= step1; i += step1 ) {
				__riscv_vse64_v_u64m1( reinterpret_cast<uint64_t *>( d + i ), v1, vlmax64_1 );
			}
		}
		for ( ; count - i >= 8; i += 8 ) {
			*reinterpret_cast<uint64_t *>( d + i ) = fill64;
		}
		for ( ; i < count; i++ ) {
			d[i] = b;
		}
		return;
	}
	const size_t vlmax = __riscv_vsetvlmax_e8m8();
	vuint8m8_t v = __riscv_vmv_v_x_u8m8( b, vlmax );
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		__riscv_vse8_v_u8m8( d + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e8m8( count - i );
		__riscv_vse8_v_u8m8( d + i, v, vl );
	}
}

void VPCALL idSIMD_RVV::Zero16( float *dst, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	vfloat32m8_t v = __riscv_vfmv_v_f_f32m8( 0.0f, vlmax );
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		__riscv_vse32_v_f32m8( dst + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		__riscv_vse32_v_f32m8( dst + i, v, vl );
	}
}

void VPCALL idSIMD_RVV::Copy16( float *dst, const float *src, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vlmax );
		__riscv_vse32_v_f32m8( dst + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t v = __riscv_vle32_v_f32m8( src + i, vl );
		__riscv_vse32_v_f32m8( dst + i, v, vl );
	}
}

void VPCALL idSIMD_RVV::Negate16( float *dst, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vuint32m8_t v = __riscv_vle32_v_u32m8( (const uint32_t *)dst + i, vlmax );
		v = __riscv_vxor_vx_u32m8( v, 0x80000000U, vlmax );
		__riscv_vse32_v_u32m8( (uint32_t *)dst + i, v, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vuint32m8_t v = __riscv_vle32_v_u32m8( (const uint32_t *)dst + i, vl );
		v = __riscv_vxor_vx_u32m8( v, 0x80000000U, vl );
		__riscv_vse32_v_u32m8( (uint32_t *)dst + i, v, vl );
	}
}

void VPCALL idSIMD_RVV::Add16( float *dst, const float *src1, const float *src2, const int count ) {
	Add( dst, src1, src2, count );
}

void VPCALL idSIMD_RVV::Sub16( float *dst, const float *src1, const float *src2, const int count ) {
	Sub( dst, src1, src2, count );
}

void VPCALL idSIMD_RVV::Mul16( float *dst, const float *src1, const float constant, const int count ) {
	Mul( dst, constant, src1, count );
}

void VPCALL idSIMD_RVV::AddAssign16( float *dst, const float *src, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vlmax );
		vfloat32m8_t s = __riscv_vle32_v_f32m8( src + i, vlmax );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfadd_vv_f32m8( d, s, vlmax ), vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vl );
		vfloat32m8_t s = __riscv_vle32_v_f32m8( src + i, vl );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfadd_vv_f32m8( d, s, vl ), vl );
	}
}

void VPCALL idSIMD_RVV::SubAssign16( float *dst, const float *src, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vlmax );
		vfloat32m8_t s = __riscv_vle32_v_f32m8( src + i, vlmax );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfsub_vv_f32m8( d, s, vlmax ), vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vl );
		vfloat32m8_t s = __riscv_vle32_v_f32m8( src + i, vl );
		__riscv_vse32_v_f32m8( dst + i, __riscv_vfsub_vv_f32m8( d, s, vl ), vl );
	}
}

void VPCALL idSIMD_RVV::MulAssign16( float *dst, const float constant, const int count ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; count - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vlmax );
		d = __riscv_vfmul_vf_f32m8( d, constant, vlmax );
		__riscv_vse32_v_f32m8( dst + i, d, vlmax );
	}
	if ( i < count ) {
		size_t vl = __riscv_vsetvl_e32m8( count - i );
		vfloat32m8_t d = __riscv_vle32_v_f32m8( dst + i, vl );
		d = __riscv_vfmul_vf_f32m8( d, constant, vl );
		__riscv_vse32_v_f32m8( dst + i, d, vl );
	}
}

int VPCALL idSIMD_RVV::CreateVertexProgramShadowCache( idVec4 *vertexCache, const idDrawVert *verts, const int numVerts ) {
	const ptrdiff_t in_stride = (ptrdiff_t)sizeof( idDrawVert );
	const ptrdiff_t out_stride = (ptrdiff_t)sizeof( idVec4 ) * 2;
	float *vf = (float *)vertexCache;
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	vfloat32m8_t ones = __riscv_vfmv_v_f_f32m8( 1.0f, vlmax );
	vfloat32m8_t zeros = __riscv_vfmv_v_f_f32m8( 0.0f, vlmax );
	int i = 0;
	for ( ; numVerts - i >= (int)vlmax; i += (int)vlmax ) {
		const idDrawVert *s = verts + i;
		vfloat32m8_t c = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 0 ), in_stride, vlmax );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 0, out_stride, c, vlmax );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 4, out_stride, c, vlmax );
		c = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 1 ), in_stride, vlmax );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 1, out_stride, c, vlmax );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 5, out_stride, c, vlmax );
		c = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 2 ), in_stride, vlmax );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 2, out_stride, c, vlmax );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 6, out_stride, c, vlmax );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 3, out_stride, ones, vlmax );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 7, out_stride, zeros, vlmax );
	}
	if ( i < numVerts ) {
		size_t vl = __riscv_vsetvl_e32m8( numVerts - i );
		const idDrawVert *s = verts + i;
		vfloat32m8_t c = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 0 ), in_stride, vl );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 0, out_stride, c, vl );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 4, out_stride, c, vl );
		c = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 1 ), in_stride, vl );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 1, out_stride, c, vl );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 5, out_stride, c, vl );
		c = __riscv_vlse32_v_f32m8( RVV_DrawVertXYZPtr( s, 2 ), in_stride, vl );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 2, out_stride, c, vl );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 6, out_stride, c, vl );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 3, out_stride, ones, vl );
		__riscv_vsse32_v_f32m8( vf + i * 8 + 7, out_stride, zeros, vl );
	}
	return numVerts * 2;
}

void VPCALL idSIMD_RVV::MixSoundTwoSpeakerMono( float *mixBuffer, const float *samples, const int numSamples, const float lastV[2], const float currentV[2] ) {
	float sL = lastV[0];
	float sR = lastV[1];
	float incL = ( currentV[0] - lastV[0] ) / (float)MIXBUFFER_SAMPLES;
	float incR = ( currentV[1] - lastV[1] ) / (float)MIXBUFFER_SAMPLES;
	assert( numSamples == MIXBUFFER_SAMPLES );
	const size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t lane_f = __riscv_vfcvt_f_xu_v_f32m4( __riscv_vid_v_u32m4( vlmax ), vlmax );
	int j = 0;
	for ( ; MIXBUFFER_SAMPLES - j >= (int)vlmax; j += (int)vlmax ) {
		vfloat32m4_t idx_f = __riscv_vfadd_vf_f32m4( lane_f, (float)j, vlmax );
		vfloat32m4_t volL = __riscv_vfadd_vf_f32m4( __riscv_vfmul_vf_f32m4( idx_f, incL, vlmax ), sL, vlmax );
		vfloat32m4_t volR = __riscv_vfadd_vf_f32m4( __riscv_vfmul_vf_f32m4( idx_f, incR, vlmax ), sR, vlmax );
		vfloat32m4_t s = __riscv_vle32_v_f32m4( samples + j, vlmax );
		/* mixBuffer is interleaved L,R,L,R — use stride 2 so the L and R lanes stay
		 * disjoint (unit-stride loads/stores overlap and corrupt each other). */
		vfloat32m4_t ml = __riscv_vlse32_v_f32m4( mixBuffer + j * 2, 2 * sizeof( float ), vlmax );
		vfloat32m4_t mr = __riscv_vlse32_v_f32m4( mixBuffer + j * 2 + 1, 2 * sizeof( float ), vlmax );
		ml = __riscv_vfmacc_vv_f32m4( ml, s, volL, vlmax );
		mr = __riscv_vfmacc_vv_f32m4( mr, s, volR, vlmax );
		__riscv_vsse32_v_f32m4( mixBuffer + j * 2, 2 * sizeof( float ), ml, vlmax );
		__riscv_vsse32_v_f32m4( mixBuffer + j * 2 + 1, 2 * sizeof( float ), mr, vlmax );
	}
#if !defined( __riscv_v_fixed_vlen ) || ( ( 4096 % ( __riscv_v_fixed_vlen / 8 ) ) != 0 )
	if ( j < MIXBUFFER_SAMPLES ) {
		size_t vl = __riscv_vsetvl_e32m4( MIXBUFFER_SAMPLES - j );
		vfloat32m4_t idx_f = __riscv_vfadd_vf_f32m4( lane_f, (float)j, vl );
		vfloat32m4_t volL = __riscv_vfadd_vf_f32m4( __riscv_vfmul_vf_f32m4( idx_f, incL, vl ), sL, vl );
		vfloat32m4_t volR = __riscv_vfadd_vf_f32m4( __riscv_vfmul_vf_f32m4( idx_f, incR, vl ), sR, vl );
		vfloat32m4_t s = __riscv_vle32_v_f32m4( samples + j, vl );
		vfloat32m4_t ml = __riscv_vlse32_v_f32m4( mixBuffer + j * 2, 2 * sizeof( float ), vl );
		vfloat32m4_t mr = __riscv_vlse32_v_f32m4( mixBuffer + j * 2 + 1, 2 * sizeof( float ), vl );
		ml = __riscv_vfmacc_vv_f32m4( ml, s, volL, vl );
		mr = __riscv_vfmacc_vv_f32m4( mr, s, volR, vl );
		__riscv_vsse32_v_f32m4( mixBuffer + j * 2, 2 * sizeof( float ), ml, vl );
		__riscv_vsse32_v_f32m4( mixBuffer + j * 2 + 1, 2 * sizeof( float ), mr, vl );
	}
#endif
}

void VPCALL idSIMD_RVV::MixSoundTwoSpeakerStereo( float *mixBuffer, const float *samples, const int numSamples, const float lastV[2], const float currentV[2] ) {
	float sL = lastV[0];
	float sR = lastV[1];
	float incL = ( currentV[0] - lastV[0] ) / (float)MIXBUFFER_SAMPLES;
	float incR = ( currentV[1] - lastV[1] ) / (float)MIXBUFFER_SAMPLES;
	assert( numSamples == MIXBUFFER_SAMPLES );
	const size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t lane_f = __riscv_vfcvt_f_xu_v_f32m4( __riscv_vid_v_u32m4( vlmax ), vlmax );
	int j = 0;
	for ( ; MIXBUFFER_SAMPLES - j >= (int)vlmax; j += (int)vlmax ) {
		vfloat32m4_t idx_f = __riscv_vfadd_vf_f32m4( lane_f, (float)j, vlmax );
		vfloat32m4_t volL = __riscv_vfadd_vf_f32m4( __riscv_vfmul_vf_f32m4( idx_f, incL, vlmax ), sL, vlmax );
		vfloat32m4_t volR = __riscv_vfadd_vf_f32m4( __riscv_vfmul_vf_f32m4( idx_f, incR, vlmax ), sR, vlmax );
		/* Both the interleaved stereo source AND the interleaved mix buffer need
		 * stride 2 so L/R channels stay disjoint. */
		vfloat32m4_t s0 = __riscv_vlse32_v_f32m4( samples + j * 2, 2 * sizeof( float ), vlmax );
		vfloat32m4_t s1 = __riscv_vlse32_v_f32m4( samples + j * 2 + 1, 2 * sizeof( float ), vlmax );
		vfloat32m4_t ml = __riscv_vlse32_v_f32m4( mixBuffer + j * 2, 2 * sizeof( float ), vlmax );
		vfloat32m4_t mr = __riscv_vlse32_v_f32m4( mixBuffer + j * 2 + 1, 2 * sizeof( float ), vlmax );
		ml = __riscv_vfmacc_vv_f32m4( ml, s0, volL, vlmax );
		mr = __riscv_vfmacc_vv_f32m4( mr, s1, volR, vlmax );
		__riscv_vsse32_v_f32m4( mixBuffer + j * 2, 2 * sizeof( float ), ml, vlmax );
		__riscv_vsse32_v_f32m4( mixBuffer + j * 2 + 1, 2 * sizeof( float ), mr, vlmax );
	}
#if !defined( __riscv_v_fixed_vlen ) || ( ( 4096 % ( __riscv_v_fixed_vlen / 8 ) ) != 0 )
	if ( j < MIXBUFFER_SAMPLES ) {
		size_t vl = __riscv_vsetvl_e32m4( MIXBUFFER_SAMPLES - j );
		vfloat32m4_t idx_f = __riscv_vfadd_vf_f32m4( lane_f, (float)j, vl );
		vfloat32m4_t volL = __riscv_vfadd_vf_f32m4( __riscv_vfmul_vf_f32m4( idx_f, incL, vl ), sL, vl );
		vfloat32m4_t volR = __riscv_vfadd_vf_f32m4( __riscv_vfmul_vf_f32m4( idx_f, incR, vl ), sR, vl );
		vfloat32m4_t s0 = __riscv_vlse32_v_f32m4( samples + j * 2, 2 * sizeof( float ), vl );
		vfloat32m4_t s1 = __riscv_vlse32_v_f32m4( samples + j * 2 + 1, 2 * sizeof( float ), vl );
		vfloat32m4_t ml = __riscv_vlse32_v_f32m4( mixBuffer + j * 2, 2 * sizeof( float ), vl );
		vfloat32m4_t mr = __riscv_vlse32_v_f32m4( mixBuffer + j * 2 + 1, 2 * sizeof( float ), vl );
		ml = __riscv_vfmacc_vv_f32m4( ml, s0, volL, vl );
		mr = __riscv_vfmacc_vv_f32m4( mr, s1, volR, vl );
		__riscv_vsse32_v_f32m4( mixBuffer + j * 2, 2 * sizeof( float ), ml, vl );
		__riscv_vsse32_v_f32m4( mixBuffer + j * 2 + 1, 2 * sizeof( float ), mr, vl );
	}
#endif
}

void VPCALL idSIMD_RVV::MixedSoundToSamples( short *samples, const float *mixBuffer, const int numSamples ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int i = 0;
	for ( ; numSamples - i >= (int)vlmax; i += (int)vlmax ) {
		vfloat32m8_t v = __riscv_vle32_v_f32m8( mixBuffer + i, vlmax );
		v = __riscv_vfmax_vf_f32m8( v, -32768.0f, vlmax );
		v = __riscv_vfmin_vf_f32m8( v, 32767.0f, vlmax );
		vint16m4_t vs = __riscv_vfncvt_rtz_x_f_w_i16m4( v, vlmax );
		__riscv_vse16_v_i16m4( samples + i, vs, vlmax );
	}
	if ( i < numSamples ) {
		size_t vl = __riscv_vsetvl_e32m8( numSamples - i );
		vfloat32m8_t v = __riscv_vle32_v_f32m8( mixBuffer + i, vl );
		v = __riscv_vfmax_vf_f32m8( v, -32768.0f, vl );
		v = __riscv_vfmin_vf_f32m8( v, 32767.0f, vl );
		vint16m4_t vs = __riscv_vfncvt_rtz_x_f_w_i16m4( v, vl );
		__riscv_vse16_v_i16m4( samples + i, vs, vl );
	}
}

static ID_INLINE const float *RVV_DrawVertNormalPtr( const idDrawVert *v, int component ) {
	return v[0].normal.ToFloatPtr() + component;
}

static ID_INLINE float *RVV_DrawVertNormalPtr( idDrawVert *v, int component ) {
	return v[0].normal.ToFloatPtr() + component;
}

static ID_INLINE const float *RVV_DrawVertTangentPtr( const idDrawVert *v, int tangentIdx, int component ) {
	return v[0].tangents[tangentIdx].ToFloatPtr() + component;
}

static ID_INLINE float *RVV_DrawVertTangentPtr( idDrawVert *v, int tangentIdx, int component ) {
	return v[0].tangents[tangentIdx].ToFloatPtr() + component;
}

static ID_INLINE void RVV_NormalizeTangentsChunk( idDrawVert *v, const ptrdiff_t stride, const size_t vl ) {
	vfloat32m4_t nx = __riscv_vlse32_v_f32m4( RVV_DrawVertNormalPtr( v, 0 ), stride, vl );
	vfloat32m4_t ny = __riscv_vlse32_v_f32m4( RVV_DrawVertNormalPtr( v, 1 ), stride, vl );
	vfloat32m4_t nz = __riscv_vlse32_v_f32m4( RVV_DrawVertNormalPtr( v, 2 ), stride, vl );
	vfloat32m4_t lensq = __riscv_vfmul_vv_f32m4( nx, nx, vl );
	lensq = __riscv_vfmacc_vv_f32m4( lensq, ny, ny, vl );
	lensq = __riscv_vfmacc_vv_f32m4( lensq, nz, nz, vl );
	// Guard degenerate zero normal; vfsqrt + vfrdiv is 2 vector FP ops and 24-bit exact.
	lensq = __riscv_vfmax_vf_f32m4( lensq, 1.17549435e-38f, vl );
	vfloat32m4_t inv_len = __riscv_vfrdiv_vf_f32m4( __riscv_vfsqrt_v_f32m4( lensq, vl ), 1.0f, vl );
	nx = __riscv_vfmul_vv_f32m4( nx, inv_len, vl );
	ny = __riscv_vfmul_vv_f32m4( ny, inv_len, vl );
	nz = __riscv_vfmul_vv_f32m4( nz, inv_len, vl );
	__riscv_vsse32_v_f32m4( RVV_DrawVertNormalPtr( v, 0 ), stride, nx, vl );
	__riscv_vsse32_v_f32m4( RVV_DrawVertNormalPtr( v, 1 ), stride, ny, vl );
	__riscv_vsse32_v_f32m4( RVV_DrawVertNormalPtr( v, 2 ), stride, nz, vl );
	for ( int j = 0; j < 2; j++ ) {
		vfloat32m4_t tx = __riscv_vlse32_v_f32m4( RVV_DrawVertTangentPtr( v, j, 0 ), stride, vl );
		vfloat32m4_t ty = __riscv_vlse32_v_f32m4( RVV_DrawVertTangentPtr( v, j, 1 ), stride, vl );
		vfloat32m4_t tz = __riscv_vlse32_v_f32m4( RVV_DrawVertTangentPtr( v, j, 2 ), stride, vl );
		vfloat32m4_t dot = __riscv_vfmul_vv_f32m4( tx, nx, vl );
		dot = __riscv_vfmacc_vv_f32m4( dot, ty, ny, vl );
		dot = __riscv_vfmacc_vv_f32m4( dot, tz, nz, vl );
		tx = __riscv_vfnmsac_vv_f32m4( tx, dot, nx, vl );
		ty = __riscv_vfnmsac_vv_f32m4( ty, dot, ny, vl );
		tz = __riscv_vfnmsac_vv_f32m4( tz, dot, nz, vl );
		vfloat32m4_t tlensq = __riscv_vfmul_vv_f32m4( tx, tx, vl );
		tlensq = __riscv_vfmacc_vv_f32m4( tlensq, ty, ty, vl );
		tlensq = __riscv_vfmacc_vv_f32m4( tlensq, tz, tz, vl );
		// Guard degenerate zero tangent.
		tlensq = __riscv_vfmax_vf_f32m4( tlensq, 1.17549435e-38f, vl );
		vfloat32m4_t inv_lt = __riscv_vfrdiv_vf_f32m4( __riscv_vfsqrt_v_f32m4( tlensq, vl ), 1.0f, vl );
		tx = __riscv_vfmul_vv_f32m4( tx, inv_lt, vl );
		ty = __riscv_vfmul_vv_f32m4( ty, inv_lt, vl );
		tz = __riscv_vfmul_vv_f32m4( tz, inv_lt, vl );
		__riscv_vsse32_v_f32m4( RVV_DrawVertTangentPtr( v, j, 0 ), stride, tx, vl );
		__riscv_vsse32_v_f32m4( RVV_DrawVertTangentPtr( v, j, 1 ), stride, ty, vl );
		__riscv_vsse32_v_f32m4( RVV_DrawVertTangentPtr( v, j, 2 ), stride, tz, vl );
	}
}

void VPCALL idSIMD_RVV::NormalizeTangents( idDrawVert *verts, const int numVerts ) {
	const ptrdiff_t stride = (ptrdiff_t)sizeof( idDrawVert );
	const size_t vlmax = __riscv_vsetvlmax_e32m4();
	int i = 0;
	for ( ; numVerts - i >= (int)vlmax; i += (int)vlmax ) {
		RVV_NormalizeTangentsChunk( verts + i, stride, vlmax );
	}
	if ( i < numVerts ) {
		size_t vl = __riscv_vsetvl_e32m4( numVerts - i );
		RVV_NormalizeTangentsChunk( verts + i, stride, vl );
	}
}

static ID_INLINE vuint8m1_t RVV_TracePointCullChunk( byte *cullBits, const float nrad, const float radius,
	const idPlane *planes, const idDrawVert *verts, const ptrdiff_t stride, const vuint8m1_t v0F, const size_t vl ) {
	vfloat32m4_t vx = __riscv_vlse32_v_f32m4( &verts[0].xyz.x, stride, vl );
	vfloat32m4_t vy = __riscv_vlse32_v_f32m4( &verts[0].xyz.y, stride, vl );
	vfloat32m4_t vz = __riscv_vlse32_v_f32m4( &verts[0].xyz.z, stride, vl );

	const float *p0 = planes[0].ToFloatPtr();
	vfloat32m4_t d0 = __riscv_vfadd_vf_f32m4( __riscv_vfmacc_vf_f32m4( __riscv_vfmacc_vf_f32m4(
		__riscv_vfmul_vf_f32m4( vx, p0[0], vl ), p0[1], vy, vl ), p0[2], vz, vl ), p0[3], vl );
	vbool8_t m00 = __riscv_vmflt_vf_f32m4_b8( d0, nrad, vl );
	vbool8_t m10 = __riscv_vmflt_vf_f32m4_b8( d0, radius, vl );

	const float *p1 = planes[1].ToFloatPtr();
	vfloat32m4_t d1 = __riscv_vfadd_vf_f32m4( __riscv_vfmacc_vf_f32m4( __riscv_vfmacc_vf_f32m4(
		__riscv_vfmul_vf_f32m4( vx, p1[0], vl ), p1[1], vy, vl ), p1[2], vz, vl ), p1[3], vl );
	vbool8_t m01 = __riscv_vmflt_vf_f32m4_b8( d1, nrad, vl );
	vbool8_t m11 = __riscv_vmflt_vf_f32m4_b8( d1, radius, vl );

	const float *p2 = planes[2].ToFloatPtr();
	vfloat32m4_t d2 = __riscv_vfadd_vf_f32m4( __riscv_vfmacc_vf_f32m4( __riscv_vfmacc_vf_f32m4(
		__riscv_vfmul_vf_f32m4( vx, p2[0], vl ), p2[1], vy, vl ), p2[2], vz, vl ), p2[3], vl );
	vbool8_t m02 = __riscv_vmflt_vf_f32m4_b8( d2, nrad, vl );
	vbool8_t m12 = __riscv_vmflt_vf_f32m4_b8( d2, radius, vl );

	const float *p3 = planes[3].ToFloatPtr();
	vfloat32m4_t d3 = __riscv_vfadd_vf_f32m4( __riscv_vfmacc_vf_f32m4( __riscv_vfmacc_vf_f32m4(
		__riscv_vfmul_vf_f32m4( vx, p3[0], vl ), p3[1], vy, vl ), p3[2], vz, vl ), p3[3], vl );
	vbool8_t m03 = __riscv_vmflt_vf_f32m4_b8( d3, nrad, vl );
	vbool8_t m13 = __riscv_vmflt_vf_f32m4_b8( d3, radius, vl );

	// Keep all e32m4 compares ahead of the single e8m1 bit-pack phase (cuts vsetvli churn 7 -> ~2).
	__asm__ ( "" : "+vr"( m00 ), "+vr"( m01 ), "+vr"( m02 ), "+vr"( m03 ),
	               "+vr"( m10 ), "+vr"( m11 ), "+vr"( m12 ), "+vr"( m13 ) );

	vuint8m1_t cull = __riscv_vxor_vx_u8m1_mu( m00, v0F, v0F, 1u << 0, vl );
	cull = __riscv_vxor_vx_u8m1_mu( m01, cull, cull, 1u << 1, vl );
	cull = __riscv_vxor_vx_u8m1_mu( m02, cull, cull, 1u << 2, vl );
	cull = __riscv_vxor_vx_u8m1_mu( m03, cull, cull, 1u << 3, vl );
	cull = __riscv_vor_vx_u8m1_mu( m10, cull, cull, 1u << 4, vl );
	cull = __riscv_vor_vx_u8m1_mu( m11, cull, cull, 1u << 5, vl );
	cull = __riscv_vor_vx_u8m1_mu( m12, cull, cull, 1u << 6, vl );
	cull = __riscv_vor_vx_u8m1_mu( m13, cull, cull, 1u << 7, vl );

	__riscv_vse8_v_u8m1( cullBits, cull, vl );
	return cull;
}

void VPCALL idSIMD_RVV::TracePointCull( byte *cullBits, byte &totalOr, const float radius, const idPlane *planes, const idDrawVert *verts, const int numVerts ) {
	if ( numVerts <= 0 ) {
		totalOr = 0;
		return;
	}
	const ptrdiff_t stride = (ptrdiff_t)sizeof( idDrawVert );
	const float nrad = -radius;

	const size_t vlmax = __riscv_vsetvlmax_e32m4(); // == vlmax for e8m1
	vuint8m1_t vTotalOr = __riscv_vmv_v_x_u8m1( 0, vlmax );
	vuint8m1_t v0F = __riscv_vmv_v_x_u8m1( 0x0F, vlmax );
	int i = 0;
	for ( ; numVerts - i >= (int)vlmax; i += (int)vlmax ) {
		vuint8m1_t cull = RVV_TracePointCullChunk( cullBits + i, nrad, radius, planes, verts + i, stride, v0F, vlmax );
		vTotalOr = __riscv_vor_vv_u8m1( vTotalOr, cull, vlmax );
	}
	if ( i < numVerts ) {
		size_t vl = __riscv_vsetvl_e32m4( numVerts - i );
		vuint8m1_t cull = RVV_TracePointCullChunk( cullBits + i, nrad, radius, planes, verts + i, stride, v0F, vl );
		vTotalOr = __riscv_vor_vv_u8m1_tu( vTotalOr, vTotalOr, cull, vl );
	}

	vuint8m1_t r = __riscv_vredor_vs_u8m1_u8m1( vTotalOr, __riscv_vmv_s_x_u8m1( 0, 1 ), vlmax );
	totalOr = __riscv_vmv_x_s_u8m1_u8( r );
}

static ID_INLINE void RVV_DecalPointCullChunk( byte *cullBits, const idPlane *planes,
	const idDrawVert *verts, const ptrdiff_t stride, const vuint8m1_t v3F, const size_t vl ) {
	vfloat32m4_t vx = __riscv_vlse32_v_f32m4( &verts[0].xyz.x, stride, vl );
	vfloat32m4_t vy = __riscv_vlse32_v_f32m4( &verts[0].xyz.y, stride, vl );
	vfloat32m4_t vz = __riscv_vlse32_v_f32m4( &verts[0].xyz.z, stride, vl );

#define RVV_PLANE_LT0( idx ) \
	__riscv_vmflt_vf_f32m4_b8( \
		__riscv_vfadd_vf_f32m4( \
			__riscv_vfmacc_vf_f32m4( \
				__riscv_vfmacc_vf_f32m4( \
					__riscv_vfmul_vf_f32m4( vx, planes[idx][0], vl ), \
					planes[idx][1], vy, vl ), \
				planes[idx][2], vz, vl ), \
			planes[idx][3], vl ), \
		0.0f, vl )
	vbool8_t m0 = RVV_PLANE_LT0( 0 );
	vbool8_t m1 = RVV_PLANE_LT0( 1 );
	vbool8_t m2 = RVV_PLANE_LT0( 2 );
	vbool8_t m3 = RVV_PLANE_LT0( 3 );
	vbool8_t m4 = RVV_PLANE_LT0( 4 );
	vbool8_t m5 = RVV_PLANE_LT0( 5 );
#undef RVV_PLANE_LT0
	__asm__ ( "" : "+vr"( m0 ), "+vr"( m1 ), "+vr"( m2 ), "+vr"( m3 ), "+vr"( m4 ), "+vr"( m5 ) );

	vuint8m1_t cull = __riscv_vxor_vx_u8m1_mu( m0, v3F, v3F, 1u << 0, vl );
	cull = __riscv_vxor_vx_u8m1_mu( m1, cull, cull, 1u << 1, vl );
	cull = __riscv_vxor_vx_u8m1_mu( m2, cull, cull, 1u << 2, vl );
	cull = __riscv_vxor_vx_u8m1_mu( m3, cull, cull, 1u << 3, vl );
	cull = __riscv_vxor_vx_u8m1_mu( m4, cull, cull, 1u << 4, vl );
	cull = __riscv_vxor_vx_u8m1_mu( m5, cull, cull, 1u << 5, vl );
	__riscv_vse8_v_u8m1( cullBits, cull, vl );
}

void VPCALL idSIMD_RVV::DecalPointCull( byte *cullBits, const idPlane *planes, const idDrawVert *verts, const int numVerts ) {
	const ptrdiff_t stride = (ptrdiff_t)sizeof( idDrawVert );
	const size_t vlmax = __riscv_vsetvlmax_e32m4(); // == vlmax for e8m1
	vuint8m1_t v3F = __riscv_vmv_v_x_u8m1( 0x3F, vlmax );
	int i = 0;
	for ( ; numVerts - i >= (int)vlmax; i += (int)vlmax ) {
		RVV_DecalPointCullChunk( cullBits + i, planes, verts + i, stride, v3F, vlmax );
	}
	if ( i < numVerts ) {
		size_t vl = __riscv_vsetvl_e32m4( numVerts - i );
		RVV_DecalPointCullChunk( cullBits + i, planes, verts + i, stride, v3F, vl );
	}
}

static ID_INLINE void RVV_OverlayPointCullChunk( byte *cullBits, idVec2 *texCoords,
	const float pnx0, const float pny0, const float pnz0, const float pd0,
	const float pnx1, const float pny1, const float pnz1, const float pd1,
	const idDrawVert *verts, const ptrdiff_t stride, const vuint8m1_t vZero, const size_t vl ) {
	vfloat32m4_t vx = __riscv_vlse32_v_f32m4( &verts[0].xyz.x, stride, vl );
	vfloat32m4_t vy = __riscv_vlse32_v_f32m4( &verts[0].xyz.y, stride, vl );
	vfloat32m4_t vz = __riscv_vlse32_v_f32m4( &verts[0].xyz.z, stride, vl );

	vfloat32m4_t d0 = __riscv_vfmul_vf_f32m4( vx, pnx0, vl );
	d0 = __riscv_vfmacc_vf_f32m4( d0, pny0, vy, vl );
	d0 = __riscv_vfmacc_vf_f32m4( d0, pnz0, vz, vl );
	d0 = __riscv_vfadd_vf_f32m4( d0, pd0, vl );

	vfloat32m4_t d1 = __riscv_vfmul_vf_f32m4( vx, pnx1, vl );
	d1 = __riscv_vfmacc_vf_f32m4( d1, pny1, vy, vl );
	d1 = __riscv_vfmacc_vf_f32m4( d1, pnz1, vz, vl );
	d1 = __riscv_vfadd_vf_f32m4( d1, pd1, vl );

	__riscv_vsse32_v_f32m4( &texCoords[0][0], sizeof( idVec2 ), d0, vl );
	__riscv_vsse32_v_f32m4( &texCoords[0][1], sizeof( idVec2 ), d1, vl );

	vbool8_t m0 = __riscv_vmflt_vf_f32m4_b8( d0, 0.0f, vl );
	vbool8_t m1 = __riscv_vmflt_vf_f32m4_b8( d1, 0.0f, vl );
	vbool8_t m2 = __riscv_vmfgt_vf_f32m4_b8( d0, 1.0f, vl );
	vbool8_t m3 = __riscv_vmfgt_vf_f32m4_b8( d1, 1.0f, vl );

	// Keep all e32m4 compares ahead of the single e8m1 bit-pack phase (cuts vsetvli churn 9 -> ~2).
	__asm__ ( "" : "+vr"( m0 ), "+vr"( m1 ), "+vr"( m2 ), "+vr"( m3 ) );

	vuint8m1_t cull = __riscv_vor_vx_u8m1_mu( m0, vZero, vZero, 1 << 0, vl );
	cull = __riscv_vor_vx_u8m1_mu( m1, cull, cull, 1 << 1, vl );
	cull = __riscv_vor_vx_u8m1_mu( m2, cull, cull, 1 << 2, vl );
	cull = __riscv_vor_vx_u8m1_mu( m3, cull, cull, 1 << 3, vl );
	__riscv_vse8_v_u8m1( cullBits, cull, vl );
}

void VPCALL idSIMD_RVV::OverlayPointCull( byte *cullBits, idVec2 *texCoords, const idPlane *planes, const idDrawVert *verts, const int numVerts ) {
	const ptrdiff_t stride = (ptrdiff_t)sizeof( idDrawVert );
	const float pnx0 = planes[0][0], pny0 = planes[0][1], pnz0 = planes[0][2], pd0 = planes[0][3];
	const float pnx1 = planes[1][0], pny1 = planes[1][1], pnz1 = planes[1][2], pd1 = planes[1][3];
	const size_t vlmax = __riscv_vsetvlmax_e32m4(); // == vlmax for e8m1
	vuint8m1_t vZero = __riscv_vmv_v_x_u8m1( 0, vlmax );
	int i = 0;
	for ( ; numVerts - i >= (int)vlmax; i += (int)vlmax ) {
		RVV_OverlayPointCullChunk( cullBits + i, texCoords + i, pnx0, pny0, pnz0, pd0, pnx1, pny1, pnz1, pd1, verts + i, stride, vZero, vlmax );
	}
	if ( i < numVerts ) {
		size_t vl = __riscv_vsetvl_e32m4( numVerts - i );
		RVV_OverlayPointCullChunk( cullBits + i, texCoords + i, pnx0, pny0, pnz0, pd0, pnx1, pny1, pnz1, pd1, verts + i, stride, vZero, vl );
	}
}

static ID_INLINE void RVV_DeriveTriPlanesChunk( idPlane *planes, const float *vf_base, const unsigned int *ui,
	const uint32_t vf, const ptrdiff_t ps, const size_t vl ) {
	vuint32m2x3_t idx = __riscv_vlseg3e32_v_u32m2x3( ui, vl );
	vuint32m2_t ab = ( vf == 64u ) ? __riscv_vsll_vx_u32m2( __riscv_vget_v_u32m2x3_u32m2( idx, 0 ), 6, vl )
	                               : __riscv_vmul_vx_u32m2( __riscv_vget_v_u32m2x3_u32m2( idx, 0 ), vf, vl );
	vuint32m2_t bb = ( vf == 64u ) ? __riscv_vsll_vx_u32m2( __riscv_vget_v_u32m2x3_u32m2( idx, 1 ), 6, vl )
	                               : __riscv_vmul_vx_u32m2( __riscv_vget_v_u32m2x3_u32m2( idx, 1 ), vf, vl );
	vuint32m2_t cb = ( vf == 64u ) ? __riscv_vsll_vx_u32m2( __riscv_vget_v_u32m2x3_u32m2( idx, 2 ), 6, vl )
	                               : __riscv_vmul_vx_u32m2( __riscv_vget_v_u32m2x3_u32m2( idx, 2 ), vf, vl );

	vfloat32m2_t ax = __riscv_vluxei32_v_f32m2( vf_base,     ab, vl );
	vfloat32m2_t ay = __riscv_vluxei32_v_f32m2( vf_base + 1, ab, vl );
	vfloat32m2_t az = __riscv_vluxei32_v_f32m2( vf_base + 2, ab, vl );

	vfloat32m2_t d0x = __riscv_vfsub_vv_f32m2( __riscv_vluxei32_v_f32m2( vf_base,     bb, vl ), ax, vl );
	vfloat32m2_t d0y = __riscv_vfsub_vv_f32m2( __riscv_vluxei32_v_f32m2( vf_base + 1, bb, vl ), ay, vl );
	vfloat32m2_t d0z = __riscv_vfsub_vv_f32m2( __riscv_vluxei32_v_f32m2( vf_base + 2, bb, vl ), az, vl );

	vfloat32m2_t d1x = __riscv_vfsub_vv_f32m2( __riscv_vluxei32_v_f32m2( vf_base,     cb, vl ), ax, vl );
	vfloat32m2_t d1y = __riscv_vfsub_vv_f32m2( __riscv_vluxei32_v_f32m2( vf_base + 1, cb, vl ), ay, vl );
	vfloat32m2_t d1z = __riscv_vfsub_vv_f32m2( __riscv_vluxei32_v_f32m2( vf_base + 2, cb, vl ), az, vl );

	/* n = d1 x d0 (matches generic); the reverse d0 x d1 would negate the plane. */
	vfloat32m2_t nx = __riscv_vfnmsac_vv_f32m2( __riscv_vfmul_vv_f32m2( d0z, d1y, vl ), d0y, d1z, vl );
	vfloat32m2_t ny = __riscv_vfnmsac_vv_f32m2( __riscv_vfmul_vv_f32m2( d0x, d1z, vl ), d0z, d1x, vl );
	vfloat32m2_t nz = __riscv_vfnmsac_vv_f32m2( __riscv_vfmul_vv_f32m2( d0y, d1x, vl ), d0x, d1y, vl );

	vfloat32m2_t len2 = __riscv_vfmul_vv_f32m2( nx, nx, vl );
	len2 = __riscv_vfmacc_vv_f32m2( len2, ny, ny, vl );
	len2 = __riscv_vfmacc_vv_f32m2( len2, nz, nz, vl );
	// Guard against zero-length degenerate triangles; vfsqrt + vfrdiv is 2 vector FP ops and 24-bit exact.
	len2 = __riscv_vfmax_vf_f32m2( len2, 1.17549435e-38f, vl );
	vfloat32m2_t inv_len = __riscv_vfrdiv_vf_f32m2( __riscv_vfsqrt_v_f32m2( len2, vl ), 1.0f, vl );
	nx = __riscv_vfmul_vv_f32m2( nx, inv_len, vl );
	ny = __riscv_vfmul_vv_f32m2( ny, inv_len, vl );
	nz = __riscv_vfmul_vv_f32m2( nz, inv_len, vl );

	vfloat32m2_t pd = __riscv_vfmul_vv_f32m2( nx, ax, vl );
	pd = __riscv_vfmacc_vv_f32m2( pd, ny, ay, vl );
	pd = __riscv_vfmacc_vv_f32m2( pd, nz, az, vl );
	pd = __riscv_vfneg_v_f32m2( pd, vl );

	float *pf = planes->ToFloatPtr();
	__riscv_vsse32_v_f32m2( pf + 0, ps, nx, vl );
	__riscv_vsse32_v_f32m2( pf + 1, ps, ny, vl );
	__riscv_vsse32_v_f32m2( pf + 2, ps, nz, vl );
	__riscv_vsse32_v_f32m2( pf + 3, ps, pd, vl );
}

void VPCALL idSIMD_RVV::DeriveTriPlanes( idPlane *planes, const idDrawVert *verts, const int numVerts, const int *indexes, const int numIndexes ) {
	const uint32_t vf = (uint32_t)sizeof( idDrawVert );	// BYTE stride: vluxei32 indexes are byte offsets
	const float *vf_base = (const float *)verts;
	const unsigned int *ui = (const unsigned int *)indexes;
	const ptrdiff_t ps = (ptrdiff_t)sizeof( idPlane );
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	int i = 0;
	int numTris = numIndexes / 3;
	for ( ; numTris - i >= (int)vlmax; i += (int)vlmax ) {
		RVV_DeriveTriPlanesChunk( planes + i, vf_base, ui + i * 3, vf, ps, vlmax );
	}
	if ( i < numTris ) {
		size_t vl = __riscv_vsetvl_e32m2( numTris - i );
		RVV_DeriveTriPlanesChunk( planes + i, vf_base, ui + i * 3, vf, ps, vl );
	}
}

static ID_INLINE void RVV_DeriveTangentsChunk( idPlane *planes, idDrawVert *verts, bool *used,
	const float *vf_base, const int *idxTri, const uint32_t vf, const ptrdiff_t ps, const size_t vl ) {
	float nx_b[32], ny_b[32], nz_b[32];
	float t0x_b[32], t0y_b[32], t0z_b[32];
	float t1x_b[32], t1y_b[32], t1z_b[32];

	vuint32m1x3_t idx = __riscv_vlseg3e32_v_u32m1x3( (const unsigned int *)idxTri, vl );
	vuint32m1_t ab = ( vf == 64u ) ? __riscv_vsll_vx_u32m1( __riscv_vget_v_u32m1x3_u32m1( idx, 0 ), 6, vl )
	                               : __riscv_vmul_vx_u32m1( __riscv_vget_v_u32m1x3_u32m1( idx, 0 ), vf, vl );
	vuint32m1_t bb = ( vf == 64u ) ? __riscv_vsll_vx_u32m1( __riscv_vget_v_u32m1x3_u32m1( idx, 1 ), 6, vl )
	                               : __riscv_vmul_vx_u32m1( __riscv_vget_v_u32m1x3_u32m1( idx, 1 ), vf, vl );
	vuint32m1_t cb = ( vf == 64u ) ? __riscv_vsll_vx_u32m1( __riscv_vget_v_u32m1x3_u32m1( idx, 2 ), 6, vl )
	                               : __riscv_vmul_vx_u32m1( __riscv_vget_v_u32m1x3_u32m1( idx, 2 ), vf, vl );

	vfloat32m1_t ax = __riscv_vluxei32_v_f32m1( vf_base + 0, ab, vl );
	vfloat32m1_t ay = __riscv_vluxei32_v_f32m1( vf_base + 1, ab, vl );
	vfloat32m1_t az = __riscv_vluxei32_v_f32m1( vf_base + 2, ab, vl );
	vfloat32m1_t as = __riscv_vluxei32_v_f32m1( vf_base + 3, ab, vl );
	vfloat32m1_t at = __riscv_vluxei32_v_f32m1( vf_base + 4, ab, vl );

	vfloat32m1_t d0x = __riscv_vfsub_vv_f32m1( __riscv_vluxei32_v_f32m1( vf_base + 0, bb, vl ), ax, vl );
	vfloat32m1_t d0y = __riscv_vfsub_vv_f32m1( __riscv_vluxei32_v_f32m1( vf_base + 1, bb, vl ), ay, vl );
	vfloat32m1_t d0z = __riscv_vfsub_vv_f32m1( __riscv_vluxei32_v_f32m1( vf_base + 2, bb, vl ), az, vl );
	vfloat32m1_t d0s = __riscv_vfsub_vv_f32m1( __riscv_vluxei32_v_f32m1( vf_base + 3, bb, vl ), as, vl );
	vfloat32m1_t d0t = __riscv_vfsub_vv_f32m1( __riscv_vluxei32_v_f32m1( vf_base + 4, bb, vl ), at, vl );

	vfloat32m1_t d1x = __riscv_vfsub_vv_f32m1( __riscv_vluxei32_v_f32m1( vf_base + 0, cb, vl ), ax, vl );
	vfloat32m1_t d1y = __riscv_vfsub_vv_f32m1( __riscv_vluxei32_v_f32m1( vf_base + 1, cb, vl ), ay, vl );
	vfloat32m1_t d1z = __riscv_vfsub_vv_f32m1( __riscv_vluxei32_v_f32m1( vf_base + 2, cb, vl ), az, vl );
	vfloat32m1_t d1s = __riscv_vfsub_vv_f32m1( __riscv_vluxei32_v_f32m1( vf_base + 3, cb, vl ), as, vl );
	vfloat32m1_t d1t = __riscv_vfsub_vv_f32m1( __riscv_vluxei32_v_f32m1( vf_base + 4, cb, vl ), at, vl );

	// Normal: n = d1 x d0
	vfloat32m1_t nx = __riscv_vfnmsac_vv_f32m1( __riscv_vfmul_vv_f32m1( d0z, d1y, vl ), d0y, d1z, vl );
	vfloat32m1_t ny = __riscv_vfnmsac_vv_f32m1( __riscv_vfmul_vv_f32m1( d0x, d1z, vl ), d0z, d1x, vl );
	vfloat32m1_t nz = __riscv_vfnmsac_vv_f32m1( __riscv_vfmul_vv_f32m1( d0y, d1x, vl ), d0x, d1y, vl );
	vfloat32m1_t nlen2 = __riscv_vfmacc_vv_f32m1( __riscv_vfmacc_vv_f32m1( __riscv_vfmul_vv_f32m1( nx, nx, vl ), ny, ny, vl ), nz, nz, vl );
	nlen2 = __riscv_vfmax_vf_f32m1( nlen2, 1.17549435e-38f, vl );
	vfloat32m1_t nf = __riscv_vfrdiv_vf_f32m1( __riscv_vfsqrt_v_f32m1( nlen2, vl ), 1.0f, vl );
	nx = __riscv_vfmul_vv_f32m1( nx, nf, vl );
	ny = __riscv_vfmul_vv_f32m1( ny, nf, vl );
	nz = __riscv_vfmul_vv_f32m1( nz, nf, vl );

	vfloat32m1_t pd = __riscv_vfneg_v_f32m1( __riscv_vfmacc_vv_f32m1( __riscv_vfmacc_vv_f32m1( __riscv_vfmul_vv_f32m1( nx, ax, vl ), ny, ay, vl ), nz, az, vl ), vl );
	float *pf = planes->ToFloatPtr();
	__riscv_vsse32_v_f32m1( pf + 0, ps, nx, vl );
	__riscv_vsse32_v_f32m1( pf + 1, ps, ny, vl );
	__riscv_vsse32_v_f32m1( pf + 2, ps, nz, vl );
	__riscv_vsse32_v_f32m1( pf + 3, ps, pd, vl );
	__riscv_vse32_v_f32m1( nx_b, nx, vl );
	__riscv_vse32_v_f32m1( ny_b, ny, vl );
	__riscv_vse32_v_f32m1( nz_b, nz, vl );

	// Area sign bit: vfsgnjx copies the exact IEEE-754 sign bit of area onto positive inv_len.
	vfloat32m1_t area = __riscv_vfnmsac_vv_f32m1( __riscv_vfmul_vv_f32m1( d0s, d1t, vl ), d0t, d1s, vl );

	// First tangent: t0 = d0.xyz * d1.t - d0.t * d1.xyz
	vfloat32m1_t t0x = __riscv_vfnmsac_vv_f32m1( __riscv_vfmul_vv_f32m1( d0x, d1t, vl ), d0t, d1x, vl );
	vfloat32m1_t t0y = __riscv_vfnmsac_vv_f32m1( __riscv_vfmul_vv_f32m1( d0y, d1t, vl ), d0t, d1y, vl );
	vfloat32m1_t t0z = __riscv_vfnmsac_vv_f32m1( __riscv_vfmul_vv_f32m1( d0z, d1t, vl ), d0t, d1z, vl );
	vfloat32m1_t t0len2 = __riscv_vfmacc_vv_f32m1( __riscv_vfmacc_vv_f32m1( __riscv_vfmul_vv_f32m1( t0x, t0x, vl ), t0y, t0y, vl ), t0z, t0z, vl );
	t0len2 = __riscv_vfmax_vf_f32m1( t0len2, 1.17549435e-38f, vl );
	vfloat32m1_t t0f = __riscv_vfsgnjx_vv_f32m1( __riscv_vfrdiv_vf_f32m1( __riscv_vfsqrt_v_f32m1( t0len2, vl ), 1.0f, vl ), area, vl );
	__riscv_vse32_v_f32m1( t0x_b, __riscv_vfmul_vv_f32m1( t0x, t0f, vl ), vl );
	__riscv_vse32_v_f32m1( t0y_b, __riscv_vfmul_vv_f32m1( t0y, t0f, vl ), vl );
	__riscv_vse32_v_f32m1( t0z_b, __riscv_vfmul_vv_f32m1( t0z, t0f, vl ), vl );

	// Second tangent: t1 = d0.s * d1.xyz - d0.xyz * d1.s
	vfloat32m1_t t1x = __riscv_vfnmsac_vv_f32m1( __riscv_vfmul_vv_f32m1( d0s, d1x, vl ), d0x, d1s, vl );
	vfloat32m1_t t1y = __riscv_vfnmsac_vv_f32m1( __riscv_vfmul_vv_f32m1( d0s, d1y, vl ), d0y, d1s, vl );
	vfloat32m1_t t1z = __riscv_vfnmsac_vv_f32m1( __riscv_vfmul_vv_f32m1( d0s, d1z, vl ), d0z, d1s, vl );
	vfloat32m1_t t1len2 = __riscv_vfmacc_vv_f32m1( __riscv_vfmacc_vv_f32m1( __riscv_vfmul_vv_f32m1( t1x, t1x, vl ), t1y, t1y, vl ), t1z, t1z, vl );
	t1len2 = __riscv_vfmax_vf_f32m1( t1len2, 1.17549435e-38f, vl );
	vfloat32m1_t t1f = __riscv_vfsgnjx_vv_f32m1( __riscv_vfrdiv_vf_f32m1( __riscv_vfsqrt_v_f32m1( t1len2, vl ), 1.0f, vl ), area, vl );
	__riscv_vse32_v_f32m1( t1x_b, __riscv_vfmul_vv_f32m1( t1x, t1f, vl ), vl );
	__riscv_vse32_v_f32m1( t1y_b, __riscv_vfmul_vv_f32m1( t1y, t1f, vl ), vl );
	__riscv_vse32_v_f32m1( t1z_b, __riscv_vfmul_vv_f32m1( t1z, t1f, vl ), vl );

#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
	for ( size_t t = 0; t < vl; t++ ) {
		const float lnx = nx_b[t], lny = ny_b[t], lnz = nz_b[t];
		const float lt0x = t0x_b[t], lt0y = t0y_b[t], lt0z = t0z_b[t];
		const float lt1x = t1x_b[t], lt1y = t1y_b[t], lt1z = t1z_b[t];
		for ( int k = 0; k < 3; k++ ) {
			const int vi = idxTri[t * 3 + k];
			idDrawVert *dv = verts + vi;
			if ( used[vi] ) {
				dv->normal.x += lnx;
				dv->normal.y += lny;
				dv->normal.z += lnz;
				dv->tangents[0].x += lt0x;
				dv->tangents[0].y += lt0y;
				dv->tangents[0].z += lt0z;
				dv->tangents[1].x += lt1x;
				dv->tangents[1].y += lt1y;
				dv->tangents[1].z += lt1z;
			} else {
				dv->normal.x = lnx;
				dv->normal.y = lny;
				dv->normal.z = lnz;
				dv->tangents[0].x = lt0x;
				dv->tangents[0].y = lt0y;
				dv->tangents[0].z = lt0z;
				dv->tangents[1].x = lt1x;
				dv->tangents[1].y = lt1y;
				dv->tangents[1].z = lt1z;
				used[vi] = true;
			}
		}
	}
}

void VPCALL idSIMD_RVV::DeriveTangents( idPlane *planes, idDrawVert *verts, const int numVerts, const int *indexes, const int numIndexes ) {
	const int numTris = numIndexes / 3;
	if ( numTris <= 0 ) {
		return;
	}
	const size_t vlmax_hw = __riscv_vsetvlmax_e32m1();
	if ( vlmax_hw < 8u ) {
		// At VLEN=128 (e32m1=4 lanes), 15 indexed gathers per chunk outcost scalar.
		idSIMD_Generic::DeriveTangents( planes, verts, numVerts, indexes, numIndexes );
		return;
	}
	bool *used = (bool *)_alloca16( numVerts * sizeof( used[0] ) );
	Memset( used, 0, numVerts * (int)sizeof( used[0] ) );

	const uint32_t vf = (uint32_t)sizeof( idDrawVert );
	const float *vf_base = (const float *)verts;
	const ptrdiff_t ps = (ptrdiff_t)sizeof( idPlane );
	const size_t chunk = ( vlmax_hw <= 32u ) ? vlmax_hw : 32u;
	int i = 0;
	for ( ; numTris - i >= (int)chunk; i += (int)chunk ) {
		RVV_DeriveTangentsChunk( planes + i, verts, used, vf_base, indexes + i * 3, vf, ps, chunk );
	}
	if ( i < numTris ) {
		size_t vl = __riscv_vsetvl_e32m1( numTris - i );
		if ( vl > 32u ) vl = 32u;
		RVV_DeriveTangentsChunk( planes + i, verts, used, vf_base, indexes + i * 3, vf, ps, vl );
	}
}

static ID_INLINE void RVV_DeriveUnsmoothedTangentsChunk( idDrawVert *verts, const dominantTri_s *dominantTris,
	const float *vf, const int vs, const int ds, const size_t vl ) {
	vuint32m1_t v2_idx = __riscv_vlse32_v_u32m1( (const uint32_t *)&dominantTris[0].v2, ds, vl );
	vuint32m1_t v3_idx = __riscv_vlse32_v_u32m1( (const uint32_t *)&dominantTris[0].v3, ds, vl );

	/* BYTE offsets (vluxei32 indexes are bytes): idx*sizeof(idDrawVert). Offset the
	 * scalar base pointer (vf + 1/2/4) instead of adding to b_off/c_off in vector regs. */
	vuint32m1_t b_off = ( vs == 64 ) ? __riscv_vsll_vx_u32m1( v2_idx, 6, vl )
	                                 : __riscv_vmul_vx_u32m1( v2_idx, vs, vl );
	vuint32m1_t c_off = ( vs == 64 ) ? __riscv_vsll_vx_u32m1( v3_idx, 6, vl )
	                                 : __riscv_vmul_vx_u32m1( v3_idx, vs, vl );

	vfloat32m1_t bx  = __riscv_vluxei32_v_f32m1( vf,     b_off, vl );
	vfloat32m1_t by  = __riscv_vluxei32_v_f32m1( vf + 1, b_off, vl );
	vfloat32m1_t bz  = __riscv_vluxei32_v_f32m1( vf + 2, b_off, vl );
	vfloat32m1_t bs1 = __riscv_vluxei32_v_f32m1( vf + 4, b_off, vl );

	vfloat32m1_t cx  = __riscv_vluxei32_v_f32m1( vf,     c_off, vl );
	vfloat32m1_t cy  = __riscv_vluxei32_v_f32m1( vf + 1, c_off, vl );
	vfloat32m1_t cz  = __riscv_vluxei32_v_f32m1( vf + 2, c_off, vl );
	vfloat32m1_t cs1 = __riscv_vluxei32_v_f32m1( vf + 4, c_off, vl );

	vfloat32m1_t ax = __riscv_vlse32_v_f32m1( &verts[0].xyz[0], vs, vl );
	vfloat32m1_t ay = __riscv_vlse32_v_f32m1( &verts[0].xyz[1], vs, vl );
	vfloat32m1_t az = __riscv_vlse32_v_f32m1( &verts[0].xyz[2], vs, vl );
	vfloat32m1_t as1 = __riscv_vlse32_v_f32m1( &verts[0].st[1], vs, vl );

	vfloat32m1_t s0 = __riscv_vlse32_v_f32m1( &dominantTris[0].normalizationScale[0], ds, vl );
	vfloat32m1_t s1 = __riscv_vlse32_v_f32m1( &dominantTris[0].normalizationScale[1], ds, vl );
	vfloat32m1_t s2 = __riscv_vlse32_v_f32m1( &dominantTris[0].normalizationScale[2], ds, vl );

	vfloat32m1_t vx = __riscv_vfsub_vv_f32m1( bx, ax, vl );
	vfloat32m1_t vy = __riscv_vfsub_vv_f32m1( by, ay, vl );
	vfloat32m1_t vz = __riscv_vfsub_vv_f32m1( bz, az, vl );
	vfloat32m1_t st_b_diff = __riscv_vfsub_vv_f32m1( bs1, as1, vl );

	vfloat32m1_t ux = __riscv_vfsub_vv_f32m1( cx, ax, vl );
	vfloat32m1_t uy = __riscv_vfsub_vv_f32m1( cy, ay, vl );
	vfloat32m1_t uz = __riscv_vfsub_vv_f32m1( cz, az, vl );
	vfloat32m1_t st_c_diff = __riscv_vfsub_vv_f32m1( cs1, as1, vl );

	vfloat32m1_t n0 = __riscv_vfmul_vv_f32m1( uy, vz, vl );
	n0 = __riscv_vfnmsac_vv_f32m1( n0, uz, vy, vl );
	n0 = __riscv_vfmul_vv_f32m1( n0, s2, vl );

	vfloat32m1_t n1 = __riscv_vfmul_vv_f32m1( uz, vx, vl );
	n1 = __riscv_vfnmsac_vv_f32m1( n1, ux, vz, vl );
	n1 = __riscv_vfmul_vv_f32m1( n1, s2, vl );

	vfloat32m1_t n2 = __riscv_vfmul_vv_f32m1( ux, vy, vl );
	n2 = __riscv_vfnmsac_vv_f32m1( n2, uy, vx, vl );
	n2 = __riscv_vfmul_vv_f32m1( n2, s2, vl );

	vfloat32m1_t t0 = __riscv_vfmul_vv_f32m1( vx, st_c_diff, vl );
	t0 = __riscv_vfnmsac_vv_f32m1( t0, st_b_diff, ux, vl );
	t0 = __riscv_vfmul_vv_f32m1( t0, s0, vl );

	vfloat32m1_t t1 = __riscv_vfmul_vv_f32m1( vy, st_c_diff, vl );
	t1 = __riscv_vfnmsac_vv_f32m1( t1, st_b_diff, uy, vl );
	t1 = __riscv_vfmul_vv_f32m1( t1, s0, vl );

	vfloat32m1_t t2 = __riscv_vfmul_vv_f32m1( vz, st_c_diff, vl );
	t2 = __riscv_vfnmsac_vv_f32m1( t2, st_b_diff, uz, vl );
	t2 = __riscv_vfmul_vv_f32m1( t2, s0, vl );

	/* bitangent = s1 * (normal x tangent): t3=n2*t1-n1*t2, t4=n0*t2-n2*t0,
	 * t5=n1*t0-n0*t1 (matches generic; the swapped operands negated the handedness). */
	vfloat32m1_t t3 = __riscv_vfmul_vv_f32m1( n2, t1, vl );
	t3 = __riscv_vfnmsac_vv_f32m1( t3, n1, t2, vl );
	t3 = __riscv_vfmul_vv_f32m1( t3, s1, vl );

	vfloat32m1_t t4 = __riscv_vfmul_vv_f32m1( n0, t2, vl );
	t4 = __riscv_vfnmsac_vv_f32m1( t4, n2, t0, vl );
	t4 = __riscv_vfmul_vv_f32m1( t4, s1, vl );

	vfloat32m1_t t5 = __riscv_vfmul_vv_f32m1( n1, t0, vl );
	t5 = __riscv_vfnmsac_vv_f32m1( t5, n0, t1, vl );
	t5 = __riscv_vfmul_vv_f32m1( t5, s1, vl );

	__riscv_vsse32_v_f32m1( &verts[0].normal[0], vs, n0, vl );
	__riscv_vsse32_v_f32m1( &verts[0].normal[1], vs, n1, vl );
	__riscv_vsse32_v_f32m1( &verts[0].normal[2], vs, n2, vl );

	__riscv_vsse32_v_f32m1( &verts[0].tangents[0][0], vs, t0, vl );
	__riscv_vsse32_v_f32m1( &verts[0].tangents[0][1], vs, t1, vl );
	__riscv_vsse32_v_f32m1( &verts[0].tangents[0][2], vs, t2, vl );

	__riscv_vsse32_v_f32m1( &verts[0].tangents[1][0], vs, t3, vl );
	__riscv_vsse32_v_f32m1( &verts[0].tangents[1][1], vs, t4, vl );
	__riscv_vsse32_v_f32m1( &verts[0].tangents[1][2], vs, t5, vl );
}

void VPCALL idSIMD_RVV::DeriveUnsmoothedTangents( idDrawVert *verts, const dominantTri_s *dominantTris, const int numVerts ) {
	const size_t vlmax = __riscv_vsetvlmax_e32m1();
	if ( vlmax < 8u ) {
		// At VLEN=128 (e32m1=4 lanes), 8 indexed gathers + segment loads/stores outcost scalar.
		idSIMD_Generic::DeriveUnsmoothedTangents( verts, dominantTris, numVerts );
		return;
	}
	const int vs = sizeof( idDrawVert );
	const int ds = sizeof( dominantTri_s );
	const float *vf = verts[0].xyz.ToFloatPtr();
	int i = 0;
	for ( ; numVerts - i >= (int)vlmax; i += (int)vlmax ) {
		RVV_DeriveUnsmoothedTangentsChunk( verts + i, dominantTris + i, vf, vs, ds, vlmax );
	}
	if ( i < numVerts ) {
		size_t vl = __riscv_vsetvl_e32m1( numVerts - i );
		RVV_DeriveUnsmoothedTangentsChunk( verts + i, dominantTris + i, vf, vs, ds, vl );
	}
}

static inline __attribute__((always_inline)) void RVV_BlendJointsCoreM1(
	vfloat32m1_t &f0, vfloat32m1_t &f1, vfloat32m1_t &f2, vfloat32m1_t &f3,
	vfloat32m1_t t0, vfloat32m1_t t1, vfloat32m1_t t2, vfloat32m1_t t3,
	const float lerp, const float lerp_m1, const size_t vl ) {
	static const float HALF_PI = 1.57079632679f;

	vfloat32m1_t cosom = __riscv_vfmul_vv_f32m1( f0, t0, vl );
	cosom = __riscv_vfmacc_vv_f32m1( cosom, f1, t1, vl );
	cosom = __riscv_vfmacc_vv_f32m1( cosom, f2, t2, vl );
	cosom = __riscv_vfmacc_vv_f32m1( cosom, f3, t3, vl );

	vbool32_t neg_cosom = __riscv_vmflt_vf_f32m1_b32( cosom, 0.0f, vl );
	cosom = __riscv_vmerge_vvm_f32m1( cosom, __riscv_vfneg_v_f32m1( cosom, vl ), neg_cosom, vl );
	t0 = __riscv_vmerge_vvm_f32m1( t0, __riscv_vfneg_v_f32m1( t0, vl ), neg_cosom, vl );
	t1 = __riscv_vmerge_vvm_f32m1( t1, __riscv_vfneg_v_f32m1( t1, vl ), neg_cosom, vl );
	t2 = __riscv_vmerge_vvm_f32m1( t2, __riscv_vfneg_v_f32m1( t2, vl ), neg_cosom, vl );
	t3 = __riscv_vmerge_vvm_f32m1( t3, __riscv_vfneg_v_f32m1( t3, vl ), neg_cosom, vl );

	vfloat32m1_t one_mcos = __riscv_vfrsub_vf_f32m1( cosom, 1.0f, vl );
	vbool32_t use_trig = __riscv_vmfgt_vf_f32m1_b32( one_mcos, 1e-6f, vl );

	vfloat32m1_t scale0 = __riscv_vfmv_v_f_f32m1( lerp_m1, vl );
	vfloat32m1_t scale1 = __riscv_vfmv_v_f_f32m1( lerp, vl );

	if ( __riscv_vfirst_m_b32( use_trig, vl ) >= 0 ) {
		// cosom >= 0, so sinom = sqrt(1 - cosom^2) >= 0 and omega = atan2(sinom, cosom) in [0, pi/2].
		vfloat32m1_t sc = __riscv_vfrsub_vf_f32m1( __riscv_vfmul_vv_f32m1( cosom, cosom, vl ), 1.0f, vl );
		sc = __riscv_vfmax_vf_f32m1( sc, 1.17549435e-38f, vl );
		vfloat32m1_t sinom = __riscv_vfsqrt_v_f32m1( sc, vl );
		vfloat32m1_t si = __riscv_vfrdiv_vf_f32m1( sinom, 1.0f, vl );

		vbool32_t swap = __riscv_vmfgt_vv_f32m1_b32( sinom, cosom, vl );
		vfloat32m1_t numa = __riscv_vmerge_vvm_f32m1( sinom, cosom, swap, vl );
		vfloat32m1_t dena = __riscv_vmerge_vvm_f32m1( cosom, sinom, swap, vl );
		vfloat32m1_t a = __riscv_vfdiv_vv_f32m1( numa, dena, vl );

		vfloat32m1_t ss = __riscv_vfmul_vv_f32m1( a, a, vl );
		vfloat32m1_t pp = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vf_f32m1( ss, 0.0028662257f, vl ), -0.0161657367f, vl );
		pp = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vv_f32m1( pp, ss, vl ), 0.0429096138f, vl );
		pp = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vv_f32m1( pp, ss, vl ), -0.0752896400f, vl );
		pp = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vv_f32m1( pp, ss, vl ), 0.1065626393f, vl );
		pp = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vv_f32m1( pp, ss, vl ), -0.1420889944f, vl );
		pp = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vv_f32m1( pp, ss, vl ), 0.1999355085f, vl );
		pp = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vv_f32m1( pp, ss, vl ), -0.3333314528f, vl );
		pp = __riscv_vfmul_vv_f32m1( pp, ss, vl );

		vfloat32m1_t pa = __riscv_vfmul_vv_f32m1( __riscv_vfadd_vf_f32m1( pp, 1.0f, vl ), a, vl );
		// Since a >= 0, swapped result is always HALF_PI - pa.
		vfloat32m1_t omega = __riscv_vmerge_vvm_f32m1( pa, __riscv_vfrsub_vf_f32m1( pa, HALF_PI, vl ), swap, vl );

		// Since omega in [0, pi/2] and lerp in (0, 1), sx_a and cx_a are already in [0, pi/2]:
		// evaluate the degree-11 minimax sin polynomial directly without range reduction.
		auto sin16_q1 = [&]( vfloat32m1_t x ) -> vfloat32m1_t {
			vfloat32m1_t x2 = __riscv_vfmul_vv_f32m1( x, x, vl );
			vfloat32m1_t rr = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vf_f32m1( x2, -2.39e-08f, vl ), 2.7526e-06f, vl );
			rr = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vv_f32m1( rr, x2, vl ), -1.98409e-04f, vl );
			rr = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vv_f32m1( rr, x2, vl ), 8.3333315e-03f, vl );
			rr = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vv_f32m1( rr, x2, vl ), -1.666666664e-01f, vl );
			rr = __riscv_vfadd_vf_f32m1( __riscv_vfmul_vv_f32m1( rr, x2, vl ), 1.0f, vl );
			return __riscv_vfmul_vv_f32m1( x, rr, vl );
		};

		vfloat32m1_t tr_s0 = __riscv_vfmul_vv_f32m1( sin16_q1( __riscv_vfmul_vf_f32m1( omega, lerp_m1, vl ) ), si, vl );
		vfloat32m1_t tr_s1 = __riscv_vfmul_vv_f32m1( sin16_q1( __riscv_vfmul_vf_f32m1( omega, lerp, vl ) ), si, vl );
		scale0 = __riscv_vmerge_vvm_f32m1( scale0, tr_s0, use_trig, vl );
		scale1 = __riscv_vmerge_vvm_f32m1( scale1, tr_s1, use_trig, vl );
	}

	f0 = __riscv_vfmacc_vv_f32m1( __riscv_vfmul_vv_f32m1( f0, scale0, vl ), t0, scale1, vl );
	f1 = __riscv_vfmacc_vv_f32m1( __riscv_vfmul_vv_f32m1( f1, scale0, vl ), t1, scale1, vl );
	f2 = __riscv_vfmacc_vv_f32m1( __riscv_vfmul_vv_f32m1( f2, scale0, vl ), t2, scale1, vl );
	f3 = __riscv_vfmacc_vv_f32m1( __riscv_vfmul_vv_f32m1( f3, scale0, vl ), t3, scale1, vl );
}

static ID_INLINE void RVV_BlendJointsContigChunk( float *jf, const float *bf,
	const float lerp, const float lerp_m1, const ptrdiff_t js, const size_t vl ) {
	vfloat32m1_t f0 = __riscv_vlse32_v_f32m1( jf + 0, js, vl );
	vfloat32m1_t f1 = __riscv_vlse32_v_f32m1( jf + 1, js, vl );
	vfloat32m1_t f2 = __riscv_vlse32_v_f32m1( jf + 2, js, vl );
	vfloat32m1_t f3 = __riscv_vlse32_v_f32m1( jf + 3, js, vl );

	vfloat32m1_t t0 = __riscv_vlse32_v_f32m1( bf + 0, js, vl );
	vfloat32m1_t t1 = __riscv_vlse32_v_f32m1( bf + 1, js, vl );
	vfloat32m1_t t2 = __riscv_vlse32_v_f32m1( bf + 2, js, vl );
	vfloat32m1_t t3 = __riscv_vlse32_v_f32m1( bf + 3, js, vl );

	RVV_BlendJointsCoreM1( f0, f1, f2, f3, t0, t1, t2, t3, lerp, lerp_m1, vl );

	__riscv_vsse32_v_f32m1( jf + 0, js, f0, vl );
	__riscv_vsse32_v_f32m1( jf + 1, js, f1, vl );
	__riscv_vsse32_v_f32m1( jf + 2, js, f2, vl );
	__riscv_vsse32_v_f32m1( jf + 3, js, f3, vl );

	vfloat32m1_t ft0 = __riscv_vlse32_v_f32m1( jf + 4, js, vl );
	vfloat32m1_t ft1 = __riscv_vlse32_v_f32m1( jf + 5, js, vl );
	vfloat32m1_t ft2 = __riscv_vlse32_v_f32m1( jf + 6, js, vl );
	vfloat32m1_t bt0 = __riscv_vlse32_v_f32m1( bf + 4, js, vl );
	vfloat32m1_t bt1 = __riscv_vlse32_v_f32m1( bf + 5, js, vl );
	vfloat32m1_t bt2 = __riscv_vlse32_v_f32m1( bf + 6, js, vl );

	__riscv_vsse32_v_f32m1( jf + 4, js, __riscv_vfmacc_vf_f32m1( ft0, lerp, __riscv_vfsub_vv_f32m1( bt0, ft0, vl ), vl ), vl );
	__riscv_vsse32_v_f32m1( jf + 5, js, __riscv_vfmacc_vf_f32m1( ft1, lerp, __riscv_vfsub_vv_f32m1( bt1, ft1, vl ), vl ), vl );
	__riscv_vsse32_v_f32m1( jf + 6, js, __riscv_vfmacc_vf_f32m1( ft2, lerp, __riscv_vfsub_vv_f32m1( bt2, ft2, vl ), vl ), vl );
}

static ID_INLINE void RVV_BlendJointsChunk( idJointQuat *joints, const float *jf, const float *bf,
	const float lerp, const float lerp_m1, const int *index, const int js, const size_t vl ) {
	vuint32m1_t idx = __riscv_vle32_v_u32m1( (const unsigned int *)index, vl );
	vuint32m1_t off = __riscv_vmul_vx_u32m1( idx, js, vl );

	vfloat32m1_t f0 = __riscv_vluxei32_v_f32m1( jf + 0, off, vl );
	vfloat32m1_t f1 = __riscv_vluxei32_v_f32m1( jf + 1, off, vl );
	vfloat32m1_t f2 = __riscv_vluxei32_v_f32m1( jf + 2, off, vl );
	vfloat32m1_t f3 = __riscv_vluxei32_v_f32m1( jf + 3, off, vl );

	vfloat32m1_t t0 = __riscv_vluxei32_v_f32m1( bf + 0, off, vl );
	vfloat32m1_t t1 = __riscv_vluxei32_v_f32m1( bf + 1, off, vl );
	vfloat32m1_t t2 = __riscv_vluxei32_v_f32m1( bf + 2, off, vl );
	vfloat32m1_t t3 = __riscv_vluxei32_v_f32m1( bf + 3, off, vl );

	RVV_BlendJointsCoreM1( f0, f1, f2, f3, t0, t1, t2, t3, lerp, lerp_m1, vl );

	__riscv_vsoxei32_v_f32m1( (float *)joints + 0, off, f0, vl );
	__riscv_vsoxei32_v_f32m1( (float *)joints + 1, off, f1, vl );
	__riscv_vsoxei32_v_f32m1( (float *)joints + 2, off, f2, vl );
	__riscv_vsoxei32_v_f32m1( (float *)joints + 3, off, f3, vl );

	vfloat32m1_t ft0 = __riscv_vluxei32_v_f32m1( jf + 4, off, vl );
	vfloat32m1_t ft1 = __riscv_vluxei32_v_f32m1( jf + 5, off, vl );
	vfloat32m1_t ft2 = __riscv_vluxei32_v_f32m1( jf + 6, off, vl );
	vfloat32m1_t bt0 = __riscv_vluxei32_v_f32m1( bf + 4, off, vl );
	vfloat32m1_t bt1 = __riscv_vluxei32_v_f32m1( bf + 5, off, vl );
	vfloat32m1_t bt2 = __riscv_vluxei32_v_f32m1( bf + 6, off, vl );

	__riscv_vsoxei32_v_f32m1( (float *)joints + 4, off, __riscv_vfmacc_vf_f32m1( ft0, lerp, __riscv_vfsub_vv_f32m1( bt0, ft0, vl ), vl ), vl );
	__riscv_vsoxei32_v_f32m1( (float *)joints + 5, off, __riscv_vfmacc_vf_f32m1( ft1, lerp, __riscv_vfsub_vv_f32m1( bt1, ft1, vl ), vl ), vl );
	__riscv_vsoxei32_v_f32m1( (float *)joints + 6, off, __riscv_vfmacc_vf_f32m1( ft2, lerp, __riscv_vfsub_vv_f32m1( bt2, ft2, vl ), vl ), vl );
}

void VPCALL idSIMD_RVV::BlendJoints( idJointQuat *joints, const idJointQuat *blendJoints, const float lerp, const int *index, const int numJoints ) {
	if ( numJoints <= 0 || lerp <= 0.0f ) { return; }

	const int js = sizeof( idJointQuat );	// BYTE stride: vluxei/vsoxei indexes are byte offsets, not element counts
	const int jf_step = js / (int)sizeof( float );
	float *jf = (float *)joints;
	const float *bf = (const float *)blendJoints;

	// Fast check: in Doom 3, ANIMCHANNEL_ALL (and most channel blends) pass contiguous index[k] = base + k.
	// Using strided vlse32/vsse32 avoids indexed gather/scatter overhead on both TCG and hardware.
	const int baseIdx = index[0];
	bool contiguous = true;
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
	for ( int k = 1; k < numJoints; k++ ) {
		if ( index[k] != baseIdx + k ) {
			contiguous = false;
			break;
		}
	}

	if ( lerp >= 1.0f ) {
		if ( contiguous ) {
			Memcpy( joints + baseIdx, blendJoints + baseIdx, numJoints * js );
			return;
		}
		const size_t vlmax4 = __riscv_vsetvlmax_e32m4();
		int i = 0;
		for ( ; numJoints - i >= (int)vlmax4; i += (int)vlmax4 ) {
			vuint32m4_t idx = __riscv_vle32_v_u32m4( (const unsigned int *)( index + i ), vlmax4 );
			vuint32m4_t off = __riscv_vmul_vx_u32m4( idx, js, vlmax4 );
			for ( int c = 0; c < 7; c++ ) {
				vfloat32m4_t v = __riscv_vluxei32_v_f32m4( bf + c, off, vlmax4 );
				__riscv_vsoxei32_v_f32m4( jf + c, off, v, vlmax4 );
			}
		}
		if ( i < numJoints ) {
			size_t vl = __riscv_vsetvl_e32m4( numJoints - i );
			vuint32m4_t idx = __riscv_vle32_v_u32m4( (const unsigned int *)( index + i ), vl );
			vuint32m4_t off = __riscv_vmul_vx_u32m4( idx, js, vl );
			for ( int c = 0; c < 7; c++ ) {
				vfloat32m4_t v = __riscv_vluxei32_v_f32m4( bf + c, off, vl );
				__riscv_vsoxei32_v_f32m4( jf + c, off, v, vl );
			}
		}
		return;
	}

	float lerp_m1 = 1.0f - lerp;
	const size_t vlmax = __riscv_vsetvlmax_e32m1();
	int i = 0;
	if ( contiguous ) {
		float *jc = jf + (ptrdiff_t)baseIdx * jf_step;
		const float *bc = bf + (ptrdiff_t)baseIdx * jf_step;
		for ( ; numJoints - i >= (int)vlmax; i += (int)vlmax ) {
			RVV_BlendJointsContigChunk( jc + (ptrdiff_t)i * jf_step, bc + (ptrdiff_t)i * jf_step, lerp, lerp_m1, js, vlmax );
		}
		if ( i < numJoints ) {
			size_t vl = __riscv_vsetvl_e32m1( numJoints - i );
			RVV_BlendJointsContigChunk( jc + (ptrdiff_t)i * jf_step, bc + (ptrdiff_t)i * jf_step, lerp, lerp_m1, js, vl );
		}
		return;
	}
	for ( ; numJoints - i >= (int)vlmax; i += (int)vlmax ) {
		RVV_BlendJointsChunk( joints, jf, bf, lerp, lerp_m1, index + i, js, vlmax );
	}
	if ( i < numJoints ) {
		size_t vl = __riscv_vsetvl_e32m1( numJoints - i );
		RVV_BlendJointsChunk( joints, jf, bf, lerp, lerp_m1, index + i, js, vl );
	}
}

static ID_INLINE void RVV_ConvertJointQuatsToJointMatsChunk( float *mf, const float *qf,
	const ptrdiff_t mstride, const ptrdiff_t qstride, const size_t vl ) {
	vfloat32m2_t qx = __riscv_vlse32_v_f32m2( qf + 0, qstride, vl );
	vfloat32m2_t qy = __riscv_vlse32_v_f32m2( qf + 1, qstride, vl );
	vfloat32m2_t qz = __riscv_vlse32_v_f32m2( qf + 2, qstride, vl );
	vfloat32m2_t qw = __riscv_vlse32_v_f32m2( qf + 3, qstride, vl );

	// Match idQuat::ToMat3 directly (unit quaternions): x2=x+x, y2=y+y, z2=z+z (no divide).
	vfloat32m2_t xs = __riscv_vfadd_vv_f32m2( qx, qx, vl );
	vfloat32m2_t ys = __riscv_vfadd_vv_f32m2( qy, qy, vl );
	vfloat32m2_t zs = __riscv_vfadd_vv_f32m2( qz, qz, vl );

	vfloat32m2_t wx = __riscv_vfmul_vv_f32m2( qw, xs, vl );
	vfloat32m2_t wy = __riscv_vfmul_vv_f32m2( qw, ys, vl );
	vfloat32m2_t wz = __riscv_vfmul_vv_f32m2( qw, zs, vl );

	vfloat32m2_t xx = __riscv_vfmul_vv_f32m2( qx, xs, vl );
	vfloat32m2_t xy = __riscv_vfmul_vv_f32m2( qx, ys, vl );
	vfloat32m2_t xz = __riscv_vfmul_vv_f32m2( qx, zs, vl );

	vfloat32m2_t yy = __riscv_vfmul_vv_f32m2( qy, ys, vl );
	vfloat32m2_t yz = __riscv_vfmul_vv_f32m2( qy, zs, vl );
	vfloat32m2_t zz = __riscv_vfmul_vv_f32m2( qz, zs, vl );

	// Store rotation rows immediately to keep live vector register pressure low (0 spills)
	__riscv_vsse32_v_f32m2( mf + 0,  mstride, __riscv_vfrsub_vf_f32m2( __riscv_vfadd_vv_f32m2( yy, zz, vl ), 1.0f, vl ), vl );
	__riscv_vsse32_v_f32m2( mf + 1,  mstride, __riscv_vfadd_vv_f32m2( xy, wz, vl ), vl );
	__riscv_vsse32_v_f32m2( mf + 2,  mstride, __riscv_vfsub_vv_f32m2( xz, wy, vl ), vl );
	__riscv_vsse32_v_f32m2( mf + 4,  mstride, __riscv_vfsub_vv_f32m2( xy, wz, vl ), vl );
	__riscv_vsse32_v_f32m2( mf + 5,  mstride, __riscv_vfrsub_vf_f32m2( __riscv_vfadd_vv_f32m2( xx, zz, vl ), 1.0f, vl ), vl );
	__riscv_vsse32_v_f32m2( mf + 6,  mstride, __riscv_vfadd_vv_f32m2( yz, wx, vl ), vl );
	__riscv_vsse32_v_f32m2( mf + 8,  mstride, __riscv_vfadd_vv_f32m2( xz, wy, vl ), vl );
	__riscv_vsse32_v_f32m2( mf + 9,  mstride, __riscv_vfsub_vv_f32m2( yz, wx, vl ), vl );
	__riscv_vsse32_v_f32m2( mf + 10, mstride, __riscv_vfrsub_vf_f32m2( __riscv_vfadd_vv_f32m2( xx, yy, vl ), 1.0f, vl ), vl );

	vfloat32m2_t tx = __riscv_vlse32_v_f32m2( qf + 4, qstride, vl );
	vfloat32m2_t ty = __riscv_vlse32_v_f32m2( qf + 5, qstride, vl );
	vfloat32m2_t tz = __riscv_vlse32_v_f32m2( qf + 6, qstride, vl );
	__riscv_vsse32_v_f32m2( mf + 3,  mstride, tx, vl );
	__riscv_vsse32_v_f32m2( mf + 7,  mstride, ty, vl );
	__riscv_vsse32_v_f32m2( mf + 11, mstride, tz, vl );
}

void VPCALL idSIMD_RVV::ConvertJointQuatsToJointMats( idJointMat *jointMats, const idJointQuat *jointQuats, const int numJoints ) {
	const int qs = sizeof( idJointQuat ) / sizeof( float );	// 7
	const int ms = sizeof( idJointMat ) / sizeof( float );		// 12
	const ptrdiff_t qstride = qs * sizeof( float );
	const ptrdiff_t mstride = ms * sizeof( float );
	const float *qf = (const float *)jointQuats;
	float *mf = (float *)jointMats;
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	int i = 0;
	for ( ; numJoints - i >= (int)vlmax; i += (int)vlmax ) {
		RVV_ConvertJointQuatsToJointMatsChunk( mf + i * ms, qf + i * qs, mstride, qstride, vlmax );
	}
	if ( i < numJoints ) {
		size_t vl = __riscv_vsetvl_e32m2( numJoints - i );
		RVV_ConvertJointQuatsToJointMatsChunk( mf + i * ms, qf + i * qs, mstride, qstride, vl );
	}
}

static ID_INLINE void RVV_ConvertJointMatsToJointQuatsChunk( float *qf, const float *mf,
	const ptrdiff_t qstride, const ptrdiff_t mstride, const size_t vl ) {
	vfloat32m2_t m00 = __riscv_vlse32_v_f32m2( mf + 0,  mstride, vl );
	vfloat32m2_t m01 = __riscv_vlse32_v_f32m2( mf + 1,  mstride, vl );
	vfloat32m2_t m02 = __riscv_vlse32_v_f32m2( mf + 2,  mstride, vl );
	vfloat32m2_t m10 = __riscv_vlse32_v_f32m2( mf + 4,  mstride, vl );
	vfloat32m2_t m11 = __riscv_vlse32_v_f32m2( mf + 5,  mstride, vl );
	vfloat32m2_t m12 = __riscv_vlse32_v_f32m2( mf + 6,  mstride, vl );
	vfloat32m2_t m20 = __riscv_vlse32_v_f32m2( mf + 8,  mstride, vl );
	vfloat32m2_t m21 = __riscv_vlse32_v_f32m2( mf + 9,  mstride, vl );
	vfloat32m2_t m22 = __riscv_vlse32_v_f32m2( mf + 10, mstride, vl );

	vfloat32m2_t trace = __riscv_vfadd_vv_f32m2( __riscv_vfadd_vv_f32m2( m00, m11, vl ), m22, vl );
	vbool16_t c_tr = __riscv_vmfgt_vf_f32m2_b16( trace, 0.0f, vl );

	vfloat32m2_t t, q0, q1, q2, q3;
	// Fast path: all joints in this chunk have trace > 0 (rotation angle < 120 deg,
	// the common case for skeletal animation) — skip all 15 vmerges and 9 fallback ops.
	if ( __riscv_vcpop_m_b16( c_tr, vl ) == vl ) {
		t = __riscv_vfadd_vf_f32m2( trace, 1.0f, vl );
		q0 = __riscv_vfsub_vv_f32m2( m12, m21, vl );
		q1 = __riscv_vfsub_vv_f32m2( m20, m02, vl );
		q2 = __riscv_vfsub_vv_f32m2( m01, m10, vl );
		q3 = t;
	} else {
		vbool16_t m11_gt_m00 = __riscv_vmfgt_vv_f32m2_b16( m11, m00, vl );
		vfloat32m2_t max01 = __riscv_vmerge_vvm_f32m2( m00, m11, m11_gt_m00, vl );
		vbool16_t m22_gt_01 = __riscv_vmfgt_vv_f32m2_b16( m22, max01, vl );

		vfloat32m2_t t0 = __riscv_vfadd_vf_f32m2( __riscv_vfsub_vv_f32m2( m00, __riscv_vfadd_vv_f32m2( m11, m22, vl ), vl ), 1.0f, vl );
		vfloat32m2_t t1 = __riscv_vfadd_vf_f32m2( __riscv_vfsub_vv_f32m2( m11, __riscv_vfadd_vv_f32m2( m22, m00, vl ), vl ), 1.0f, vl );
		vfloat32m2_t t2 = __riscv_vfadd_vf_f32m2( __riscv_vfsub_vv_f32m2( m22, __riscv_vfadd_vv_f32m2( m00, m11, vl ), vl ), 1.0f, vl );
		vfloat32m2_t t3 = __riscv_vfadd_vf_f32m2( trace, 1.0f, vl );

		t = __riscv_vmerge_vvm_f32m2( __riscv_vmerge_vvm_f32m2( __riscv_vmerge_vvm_f32m2( t0, t1, m11_gt_m00, vl ), t2, m22_gt_01, vl ), t3, c_tr, vl );

		vfloat32m2_t p01 = __riscv_vfadd_vv_f32m2( m01, m10, vl );
		vfloat32m2_t p02 = __riscv_vfadd_vv_f32m2( m02, m20, vl );
		vfloat32m2_t p12 = __riscv_vfadd_vv_f32m2( m12, m21, vl );
		vfloat32m2_t d12 = __riscv_vfsub_vv_f32m2( m12, m21, vl );
		vfloat32m2_t d20 = __riscv_vfsub_vv_f32m2( m20, m02, vl );
		vfloat32m2_t d01 = __riscv_vfsub_vv_f32m2( m01, m10, vl );

		q0 = __riscv_vmerge_vvm_f32m2( __riscv_vmerge_vvm_f32m2( __riscv_vmerge_vvm_f32m2( t, p01, m11_gt_m00, vl ), p02, m22_gt_01, vl ), d12, c_tr, vl );
		q1 = __riscv_vmerge_vvm_f32m2( __riscv_vmerge_vvm_f32m2( __riscv_vmerge_vvm_f32m2( p01, t, m11_gt_m00, vl ), p12, m22_gt_01, vl ), d20, c_tr, vl );
		q2 = __riscv_vmerge_vvm_f32m2( __riscv_vmerge_vvm_f32m2( __riscv_vmerge_vvm_f32m2( p02, p12, m11_gt_m00, vl ), t, m22_gt_01, vl ), d01, c_tr, vl );
		q3 = __riscv_vmerge_vvm_f32m2( __riscv_vmerge_vvm_f32m2( __riscv_vmerge_vvm_f32m2( d12, d20, m11_gt_m00, vl ), d01, m22_gt_01, vl ), t, c_tr, vl );
	}

	// Materialize vMinEps here (after m00..m22 are dead -> 0 vector spills!) so vfmax_vv hits inline AVX2.
	float minEps = 1.17549435e-38f;
	__asm__ ( "" : "+f"( minEps ) );
	vfloat32m2_t vMinEps = __riscv_vfmv_v_f_f32m2( minEps, vl );
	vfloat32m2_t s = __riscv_vfrdiv_vf_f32m2( __riscv_vfsqrt_v_f32m2( __riscv_vfmax_vv_f32m2( t, vMinEps, vl ), vl ), 0.5f, vl );

	__riscv_vsse32_v_f32m2( qf + 0, qstride, __riscv_vfmul_vv_f32m2( q0, s, vl ), vl );
	__riscv_vsse32_v_f32m2( qf + 1, qstride, __riscv_vfmul_vv_f32m2( q1, s, vl ), vl );
	__riscv_vsse32_v_f32m2( qf + 2, qstride, __riscv_vfmul_vv_f32m2( q2, s, vl ), vl );
	__riscv_vsse32_v_f32m2( qf + 3, qstride, __riscv_vfmul_vv_f32m2( q3, s, vl ), vl );

	// Copy translation
	__riscv_vsse32_v_f32m2( qf + 4, qstride, __riscv_vlse32_v_f32m2( mf + 3,  mstride, vl ), vl );
	__riscv_vsse32_v_f32m2( qf + 5, qstride, __riscv_vlse32_v_f32m2( mf + 7,  mstride, vl ), vl );
	__riscv_vsse32_v_f32m2( qf + 6, qstride, __riscv_vlse32_v_f32m2( mf + 11, mstride, vl ), vl );
}

void VPCALL idSIMD_RVV::ConvertJointMatsToJointQuats( idJointQuat *jointQuats, const idJointMat *jointMats, const int numJoints ) {
	const int qs = sizeof( idJointQuat ) / sizeof( float );	// 7
	const int ms = sizeof( idJointMat ) / sizeof( float );		// 12
	const ptrdiff_t qstride = qs * sizeof( float );
	const ptrdiff_t mstride = ms * sizeof( float );
	const float *mf = (const float *)jointMats;
	float *qf = (float *)jointQuats;
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	int i = 0;
	for ( ; numJoints - i >= (int)vlmax; i += (int)vlmax ) {
		RVV_ConvertJointMatsToJointQuatsChunk( qf + i * qs, mf + i * ms, qstride, mstride, vlmax );
	}
	if ( i < numJoints ) {
		size_t vl = __riscv_vsetvl_e32m2( numJoints - i );
		RVV_ConvertJointMatsToJointQuatsChunk( qf + i * qs, mf + i * ms, qstride, mstride, vl );
	}
}

void VPCALL idSIMD_RVV::TransformJoints( idJointMat *jointMats, const int *parents, const int firstJoint, const int lastJoint ) {
	static const float unit3[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	int i;
#if defined( __riscv_v_fixed_vlen ) && ( __riscv_v_fixed_vlen == 256 )
	const size_t vl = __riscv_vsetvlmax_e32mf2(); // exact 4 lanes == VLMAX -> inline MO_128
	vfloat32mf2_t v_unit3 = __riscv_vle32_v_f32mf2( unit3, vl );
	for ( i = firstJoint; i <= lastJoint; i++ ) {
		assert( parents[i] < i );
		float *child = jointMats[i].ToFloatPtr();
		const float *parent = jointMats[parents[i]].ToFloatPtr();

		vfloat32mf2_t cr0 = __riscv_vle32_v_f32mf2( child,     vl );
		vfloat32mf2_t cr1 = __riscv_vle32_v_f32mf2( child + 4, vl );
		vfloat32mf2_t cr2 = __riscv_vle32_v_f32mf2( child + 8, vl );

		vfloat32mf2_t r0 = __riscv_vfmacc_vf_f32mf2( __riscv_vfmacc_vf_f32mf2(
			__riscv_vfmacc_vf_f32mf2( __riscv_vfmul_vf_f32mf2( cr0, parent[0], vl ), parent[1], cr1, vl ),
			parent[2], cr2, vl ), parent[3], v_unit3, vl );
		vfloat32mf2_t r1 = __riscv_vfmacc_vf_f32mf2( __riscv_vfmacc_vf_f32mf2(
			__riscv_vfmacc_vf_f32mf2( __riscv_vfmul_vf_f32mf2( cr0, parent[4], vl ), parent[5], cr1, vl ),
			parent[6], cr2, vl ), parent[7], v_unit3, vl );
		vfloat32mf2_t r2 = __riscv_vfmacc_vf_f32mf2( __riscv_vfmacc_vf_f32mf2(
			__riscv_vfmacc_vf_f32mf2( __riscv_vfmul_vf_f32mf2( cr0, parent[8], vl ), parent[9], cr1, vl ),
			parent[10], cr2, vl ), parent[11], v_unit3, vl );
		__riscv_vse32_v_f32mf2( child,     r0, vl );
		__riscv_vse32_v_f32mf2( child + 4, r1, vl );
		__riscv_vse32_v_f32mf2( child + 8, r2, vl );
	}
#else
#if defined( __riscv_v_fixed_vlen ) && ( __riscv_v_fixed_vlen == 128 )
	const size_t vl = __riscv_vsetvlmax_e32m1(); // exact 4 lanes == VLMAX -> inline MO_128
#else
	const size_t vl = 4;
#endif
	vfloat32m1_t v_unit3 = __riscv_vle32_v_f32m1( unit3, vl );
	for ( i = firstJoint; i <= lastJoint; i++ ) {
		assert( parents[i] < i );
		float *child = jointMats[i].ToFloatPtr();
		const float *parent = jointMats[parents[i]].ToFloatPtr();

		vfloat32m1_t cr0 = __riscv_vle32_v_f32m1( child,     vl );
		vfloat32m1_t cr1 = __riscv_vle32_v_f32m1( child + 4, vl );
		vfloat32m1_t cr2 = __riscv_vle32_v_f32m1( child + 8, vl );

		vfloat32m1_t r0 = __riscv_vfmacc_vf_f32m1( __riscv_vfmacc_vf_f32m1(
			__riscv_vfmacc_vf_f32m1( __riscv_vfmul_vf_f32m1( cr0, parent[0], vl ), parent[1], cr1, vl ),
			parent[2], cr2, vl ), parent[3], v_unit3, vl );
		vfloat32m1_t r1 = __riscv_vfmacc_vf_f32m1( __riscv_vfmacc_vf_f32m1(
			__riscv_vfmacc_vf_f32m1( __riscv_vfmul_vf_f32m1( cr0, parent[4], vl ), parent[5], cr1, vl ),
			parent[6], cr2, vl ), parent[7], v_unit3, vl );
		vfloat32m1_t r2 = __riscv_vfmacc_vf_f32m1( __riscv_vfmacc_vf_f32m1(
			__riscv_vfmacc_vf_f32m1( __riscv_vfmul_vf_f32m1( cr0, parent[8], vl ), parent[9], cr1, vl ),
			parent[10], cr2, vl ), parent[11], v_unit3, vl );
		__riscv_vse32_v_f32m1( child,     r0, vl );
		__riscv_vse32_v_f32m1( child + 4, r1, vl );
		__riscv_vse32_v_f32m1( child + 8, r2, vl );
	}
#endif
}

void VPCALL idSIMD_RVV::UntransformJoints( idJointMat *jointMats, const int *parents, const int firstJoint, const int lastJoint ) {
	static const float unit3[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	int i;
#if defined( __riscv_v_fixed_vlen ) && ( __riscv_v_fixed_vlen == 256 )
	const size_t vl = __riscv_vsetvlmax_e32mf2(); // exact 4 lanes == VLMAX -> inline MO_128
	vfloat32mf2_t v_unit3 = __riscv_vle32_v_f32mf2( unit3, vl );
	for ( i = lastJoint; i >= firstJoint; i-- ) {
		assert( parents[i] < i );
		float *child = jointMats[i].ToFloatPtr();
		const float *parent = jointMats[parents[i]].ToFloatPtr();

		vfloat32mf2_t cr0 = __riscv_vfmacc_vf_f32mf2( __riscv_vle32_v_f32mf2( child,     vl ), -parent[3],  v_unit3, vl );
		vfloat32mf2_t cr1 = __riscv_vfmacc_vf_f32mf2( __riscv_vle32_v_f32mf2( child + 4, vl ), -parent[7],  v_unit3, vl );
		vfloat32mf2_t cr2 = __riscv_vfmacc_vf_f32mf2( __riscv_vle32_v_f32mf2( child + 8, vl ), -parent[11], v_unit3, vl );

		vfloat32mf2_t r0 = __riscv_vfmacc_vf_f32mf2( __riscv_vfmacc_vf_f32mf2( __riscv_vfmul_vf_f32mf2( cr0, parent[0], vl ), parent[4], cr1, vl ), parent[8],  cr2, vl );
		vfloat32mf2_t r1 = __riscv_vfmacc_vf_f32mf2( __riscv_vfmacc_vf_f32mf2( __riscv_vfmul_vf_f32mf2( cr0, parent[1], vl ), parent[5], cr1, vl ), parent[9],  cr2, vl );
		vfloat32mf2_t r2 = __riscv_vfmacc_vf_f32mf2( __riscv_vfmacc_vf_f32mf2( __riscv_vfmul_vf_f32mf2( cr0, parent[2], vl ), parent[6], cr1, vl ), parent[10], cr2, vl );
		__riscv_vse32_v_f32mf2( child,     r0, vl );
		__riscv_vse32_v_f32mf2( child + 4, r1, vl );
		__riscv_vse32_v_f32mf2( child + 8, r2, vl );
	}
#else
#if defined( __riscv_v_fixed_vlen ) && ( __riscv_v_fixed_vlen == 128 )
	const size_t vl = __riscv_vsetvlmax_e32m1(); // exact 4 lanes == VLMAX -> inline MO_128
#else
	const size_t vl = 4;
#endif
	vfloat32m1_t v_unit3 = __riscv_vle32_v_f32m1( unit3, vl );
	for ( i = lastJoint; i >= firstJoint; i-- ) {
		assert( parents[i] < i );
		float *child = jointMats[i].ToFloatPtr();
		const float *parent = jointMats[parents[i]].ToFloatPtr();

		vfloat32m1_t cr0 = __riscv_vfmacc_vf_f32m1( __riscv_vle32_v_f32m1( child,     vl ), -parent[3],  v_unit3, vl );
		vfloat32m1_t cr1 = __riscv_vfmacc_vf_f32m1( __riscv_vle32_v_f32m1( child + 4, vl ), -parent[7],  v_unit3, vl );
		vfloat32m1_t cr2 = __riscv_vfmacc_vf_f32m1( __riscv_vle32_v_f32m1( child + 8, vl ), -parent[11], v_unit3, vl );

		vfloat32m1_t r0 = __riscv_vfmacc_vf_f32m1( __riscv_vfmacc_vf_f32m1( __riscv_vfmul_vf_f32m1( cr0, parent[0], vl ), parent[4], cr1, vl ), parent[8],  cr2, vl );
		vfloat32m1_t r1 = __riscv_vfmacc_vf_f32m1( __riscv_vfmacc_vf_f32m1( __riscv_vfmul_vf_f32m1( cr0, parent[1], vl ), parent[5], cr1, vl ), parent[9],  cr2, vl );
		vfloat32m1_t r2 = __riscv_vfmacc_vf_f32m1( __riscv_vfmacc_vf_f32m1( __riscv_vfmul_vf_f32m1( cr0, parent[2], vl ), parent[6], cr1, vl ), parent[10], cr2, vl );
		__riscv_vse32_v_f32m1( child,     r0, vl );
		__riscv_vse32_v_f32m1( child + 4, r1, vl );
		__riscv_vse32_v_f32m1( child + 8, r2, vl );
	}
#endif
}

static ID_INLINE void RVV_TransformVertsChunk( idDrawVert *verts, const int numVerts, int &vi,
	bool &hasPartial, float &ax, float &ay, float &az,
	const float *jf, const idVec4 *weights, const int *idxPair, const ptrdiff_t vs, const size_t vl ) {
	float bx[32], by[32], bz[32];

	vuint32m2x2_t idx = __riscv_vlseg2e32_v_u32m2x2( (const uint32_t *)idxPair, vl );
	vuint32m2_t off = __riscv_vget_v_u32m2x2_u32m2( idx, 0 );
	vuint32m2_t flg = __riscv_vget_v_u32m2x2_u32m2( idx, 1 );

	vfloat32m2x4_t wv = __riscv_vlseg4e32_v_f32m2x4( weights[0].ToFloatPtr(), vl );
	vfloat32m2_t wx = __riscv_vget_v_f32m2x4_f32m2( wv, 0 );
	vfloat32m2_t wy = __riscv_vget_v_f32m2x4_f32m2( wv, 1 );
	vfloat32m2_t wz = __riscv_vget_v_f32m2x4_f32m2( wv, 2 );
	vfloat32m2_t ww = __riscv_vget_v_f32m2x4_f32m2( wv, 3 );

	vfloat32m2_t rx = __riscv_vfmul_vv_f32m2( __riscv_vluxei32_v_f32m2( jf + 0, off, vl ), wx, vl );
	rx = __riscv_vfmacc_vv_f32m2( rx, __riscv_vluxei32_v_f32m2( jf + 1, off, vl ), wy, vl );
	rx = __riscv_vfmacc_vv_f32m2( rx, __riscv_vluxei32_v_f32m2( jf + 2, off, vl ), wz, vl );
	rx = __riscv_vfmacc_vv_f32m2( rx, __riscv_vluxei32_v_f32m2( jf + 3, off, vl ), ww, vl );

	vfloat32m2_t ry = __riscv_vfmul_vv_f32m2( __riscv_vluxei32_v_f32m2( jf + 4, off, vl ), wx, vl );
	ry = __riscv_vfmacc_vv_f32m2( ry, __riscv_vluxei32_v_f32m2( jf + 5, off, vl ), wy, vl );
	ry = __riscv_vfmacc_vv_f32m2( ry, __riscv_vluxei32_v_f32m2( jf + 6, off, vl ), wz, vl );
	ry = __riscv_vfmacc_vv_f32m2( ry, __riscv_vluxei32_v_f32m2( jf + 7, off, vl ), ww, vl );

	vfloat32m2_t rz = __riscv_vfmul_vv_f32m2( __riscv_vluxei32_v_f32m2( jf + 8, off, vl ), wx, vl );
	rz = __riscv_vfmacc_vv_f32m2( rz, __riscv_vluxei32_v_f32m2( jf + 9, off, vl ), wy, vl );
	rz = __riscv_vfmacc_vv_f32m2( rz, __riscv_vluxei32_v_f32m2( jf + 10, off, vl ), wz, vl );
	rz = __riscv_vfmacc_vv_f32m2( rz, __riscv_vluxei32_v_f32m2( jf + 11, off, vl ), ww, vl );

	// Fast path: all vl weights are single-weight vertices -> direct strided store, zero scalar accumulation.
	if ( !hasPartial && ( numVerts - vi ) >= (int)vl &&
		 __riscv_vcpop_m_b16( __riscv_vmseq_vx_u32m2_b16( flg, 0u, vl ), vl ) == 0u ) {
		__riscv_vsse32_v_f32m2( &verts[vi].xyz.x, vs, rx, vl );
		__riscv_vsse32_v_f32m2( &verts[vi].xyz.y, vs, ry, vl );
		__riscv_vsse32_v_f32m2( &verts[vi].xyz.z, vs, rz, vl );
		vi += (int)vl;
		return;
	}

	__riscv_vse32_v_f32m2( bx, rx, vl );
	__riscv_vse32_v_f32m2( by, ry, vl );
	__riscv_vse32_v_f32m2( bz, rz, vl );

	for ( size_t t = 0; t < vl && vi < numVerts; t++ ) {
		if ( !hasPartial ) {
			ax = bx[t];
			ay = by[t];
			az = bz[t];
		} else {
			ax += bx[t];
			ay += by[t];
			az += bz[t];
		}
		if ( idxPair[t * 2 + 1] != 0 ) {
			verts[vi].xyz.x = ax;
			verts[vi].xyz.y = ay;
			verts[vi].xyz.z = az;
			vi++;
			hasPartial = false;
		} else {
			hasPartial = true;
		}
	}
}

void VPCALL idSIMD_RVV::TransformVerts( idDrawVert *verts, const int numVerts, const idJointMat *joints, const idVec4 *weights, const int *index, const int numWeights ) {
	if ( numVerts <= 0 || numWeights <= 0 ) {
		return;
	}
	const float *jf = (const float *)joints;
	const ptrdiff_t vs = (ptrdiff_t)sizeof( idDrawVert );
	const size_t vlmax_hw = __riscv_vsetvlmax_e32m2();
	if ( vlmax_hw < 16u ) {
		// At VLEN=128 (e32m2=8 lanes), vlseg+vluxei32 TCG helper calls outcost
		// scalar on MD5 skinning; keep the RVV path for VLEN>=256 (1.35x).
		idSIMD_Generic::TransformVerts( verts, numVerts, joints, weights, index, numWeights );
		return;
	}
	const size_t chunk = ( vlmax_hw <= 32u ) ? vlmax_hw : 32u;
	int vi = 0;
	bool hasPartial = false;
	float ax = 0.0f, ay = 0.0f, az = 0.0f;
	int j = 0;
	for ( ; numWeights - j >= (int)chunk && vi < numVerts; j += (int)chunk ) {
		RVV_TransformVertsChunk( verts, numVerts, vi, hasPartial, ax, ay, az, jf, weights + j, index + j * 2, vs, chunk );
	}
	if ( j < numWeights && vi < numVerts ) {
		size_t vl = __riscv_vsetvl_e32m2( numWeights - j );
		if ( vl > 32u ) vl = 32u;
		RVV_TransformVertsChunk( verts, numVerts, vi, hasPartial, ax, ay, az, jf, weights + j, index + j * 2, vs, vl );
	}
}

static ID_INLINE void RVV_CreateTextureSpaceLightVectorsChunk( idVec3 *lightVectors,
	const float lx, const float ly, const float lz, const idDrawVert *v, const ptrdiff_t vs, const size_t vl ) {
	vfloat32m2_t dx = __riscv_vfrsub_vf_f32m2( __riscv_vlse32_v_f32m2( &v->xyz.x, vs, vl ), lx, vl );
	vfloat32m2_t dy = __riscv_vfrsub_vf_f32m2( __riscv_vlse32_v_f32m2( &v->xyz.y, vs, vl ), ly, vl );
	vfloat32m2_t dz = __riscv_vfrsub_vf_f32m2( __riscv_vlse32_v_f32m2( &v->xyz.z, vs, vl ), lz, vl );

	vfloat32m2_t r0 = __riscv_vfmul_vv_f32m2( dx, __riscv_vlse32_v_f32m2( &v->tangents[0].x, vs, vl ), vl );
	r0 = __riscv_vfmacc_vv_f32m2( r0, dy, __riscv_vlse32_v_f32m2( &v->tangents[0].y, vs, vl ), vl );
	r0 = __riscv_vfmacc_vv_f32m2( r0, dz, __riscv_vlse32_v_f32m2( &v->tangents[0].z, vs, vl ), vl );

	vfloat32m2_t r1 = __riscv_vfmul_vv_f32m2( dx, __riscv_vlse32_v_f32m2( &v->tangents[1].x, vs, vl ), vl );
	r1 = __riscv_vfmacc_vv_f32m2( r1, dy, __riscv_vlse32_v_f32m2( &v->tangents[1].y, vs, vl ), vl );
	r1 = __riscv_vfmacc_vv_f32m2( r1, dz, __riscv_vlse32_v_f32m2( &v->tangents[1].z, vs, vl ), vl );

	vfloat32m2_t r2 = __riscv_vfmul_vv_f32m2( dx, __riscv_vlse32_v_f32m2( &v->normal.x, vs, vl ), vl );
	r2 = __riscv_vfmacc_vv_f32m2( r2, dy, __riscv_vlse32_v_f32m2( &v->normal.y, vs, vl ), vl );
	r2 = __riscv_vfmacc_vv_f32m2( r2, dz, __riscv_vlse32_v_f32m2( &v->normal.z, vs, vl ), vl );

	__riscv_vsse32_v_f32m2( &lightVectors[0].x, sizeof( idVec3 ), r0, vl );
	__riscv_vsse32_v_f32m2( &lightVectors[0].y, sizeof( idVec3 ), r1, vl );
	__riscv_vsse32_v_f32m2( &lightVectors[0].z, sizeof( idVec3 ), r2, vl );
}

void VPCALL idSIMD_RVV::CreateTextureSpaceLightVectors( idVec3 *lightVectors, const idVec3 &lightOrigin, const idDrawVert *verts, const int numVerts, const int *indexes, const int numIndexes ) {
	const ptrdiff_t vs = (ptrdiff_t)sizeof( idDrawVert );
	const float lx = lightOrigin.x, ly = lightOrigin.y, lz = lightOrigin.z;
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	int i = 0;
	for ( ; numVerts - i >= (int)vlmax; i += (int)vlmax ) {
		RVV_CreateTextureSpaceLightVectorsChunk( lightVectors + i, lx, ly, lz, verts + i, vs, vlmax );
	}
	if ( i < numVerts ) {
		size_t vl = __riscv_vsetvl_e32m2( numVerts - i );
		RVV_CreateTextureSpaceLightVectorsChunk( lightVectors + i, lx, ly, lz, verts + i, vs, vl );
	}
}

static ID_INLINE void RVV_CreateSpecularTextureCoordsChunk( idVec4 *texCoords,
	const float lx, const float ly, const float lz,
	const float ox, const float oy, const float oz,
	const idDrawVert *v, const ptrdiff_t vs, const vfloat32m1_t vOne, const size_t vl ) {
	vfloat32m1_t vx = __riscv_vlse32_v_f32m1( &v->xyz.x, vs, vl );
	vfloat32m1_t vy = __riscv_vlse32_v_f32m1( &v->xyz.y, vs, vl );
	vfloat32m1_t vz = __riscv_vlse32_v_f32m1( &v->xyz.z, vs, vl );

	vfloat32m1_t ldx = __riscv_vfrsub_vf_f32m1( vx, lx, vl );
	vfloat32m1_t ldy = __riscv_vfrsub_vf_f32m1( vy, ly, vl );
	vfloat32m1_t ldz = __riscv_vfrsub_vf_f32m1( vz, lz, vl );
	{
		vfloat32m1_t ls = __riscv_vfmacc_vv_f32m1( __riscv_vfmacc_vv_f32m1( __riscv_vfmul_vv_f32m1( ldx, ldx, vl ), ldy, ldy, vl ), ldz, ldz, vl );
		ls = __riscv_vfmax_vf_f32m1( ls, 1.17549435e-38f, vl );
		vfloat32m1_t rs = __riscv_vfrdiv_vf_f32m1( __riscv_vfsqrt_v_f32m1( ls, vl ), 1.0f, vl );
		ldx = __riscv_vfmul_vv_f32m1( ldx, rs, vl );
		ldy = __riscv_vfmul_vv_f32m1( ldy, rs, vl );
		ldz = __riscv_vfmul_vv_f32m1( ldz, rs, vl );
	}

	vfloat32m1_t vdx = __riscv_vfrsub_vf_f32m1( vx, ox, vl );
	vfloat32m1_t vdy = __riscv_vfrsub_vf_f32m1( vy, oy, vl );
	vfloat32m1_t vdz = __riscv_vfrsub_vf_f32m1( vz, oz, vl );
	{
		vfloat32m1_t vs_ = __riscv_vfmacc_vv_f32m1( __riscv_vfmacc_vv_f32m1( __riscv_vfmul_vv_f32m1( vdx, vdx, vl ), vdy, vdy, vl ), vdz, vdz, vl );
		vs_ = __riscv_vfmax_vf_f32m1( vs_, 1.17549435e-38f, vl );
		vfloat32m1_t rs = __riscv_vfrdiv_vf_f32m1( __riscv_vfsqrt_v_f32m1( vs_, vl ), 1.0f, vl );
		ldx = __riscv_vfmacc_vv_f32m1( ldx, vdx, rs, vl );
		ldy = __riscv_vfmacc_vv_f32m1( ldy, vdy, rs, vl );
		ldz = __riscv_vfmacc_vv_f32m1( ldz, vdz, rs, vl );
	}

	vfloat32m1_t r0 = __riscv_vfmul_vv_f32m1( ldx, __riscv_vlse32_v_f32m1( &v->tangents[0].x, vs, vl ), vl );
	r0 = __riscv_vfmacc_vv_f32m1( r0, ldy, __riscv_vlse32_v_f32m1( &v->tangents[0].y, vs, vl ), vl );
	r0 = __riscv_vfmacc_vv_f32m1( r0, ldz, __riscv_vlse32_v_f32m1( &v->tangents[0].z, vs, vl ), vl );
	__riscv_vsse32_v_f32m1( &texCoords[0].x, sizeof( idVec4 ), r0, vl );

	vfloat32m1_t r1 = __riscv_vfmul_vv_f32m1( ldx, __riscv_vlse32_v_f32m1( &v->tangents[1].x, vs, vl ), vl );
	r1 = __riscv_vfmacc_vv_f32m1( r1, ldy, __riscv_vlse32_v_f32m1( &v->tangents[1].y, vs, vl ), vl );
	r1 = __riscv_vfmacc_vv_f32m1( r1, ldz, __riscv_vlse32_v_f32m1( &v->tangents[1].z, vs, vl ), vl );
	__riscv_vsse32_v_f32m1( &texCoords[0].y, sizeof( idVec4 ), r1, vl );

	vfloat32m1_t r2 = __riscv_vfmul_vv_f32m1( ldx, __riscv_vlse32_v_f32m1( &v->normal.x, vs, vl ), vl );
	r2 = __riscv_vfmacc_vv_f32m1( r2, ldy, __riscv_vlse32_v_f32m1( &v->normal.y, vs, vl ), vl );
	r2 = __riscv_vfmacc_vv_f32m1( r2, ldz, __riscv_vlse32_v_f32m1( &v->normal.z, vs, vl ), vl );
	__riscv_vsse32_v_f32m1( &texCoords[0].z, sizeof( idVec4 ), r2, vl );

	__riscv_vsse32_v_f32m1( &texCoords[0].w, sizeof( idVec4 ), vOne, vl );
}

void VPCALL idSIMD_RVV::CreateSpecularTextureCoords( idVec4 *texCoords, const idVec3 &lightOrigin, const idVec3 &viewOrigin, const idDrawVert *verts, const int numVerts, const int *indexes, const int numIndexes ) {
	const ptrdiff_t vs = (ptrdiff_t)sizeof( idDrawVert );
	const float lx = lightOrigin.x, ly = lightOrigin.y, lz = lightOrigin.z;
	const float ox = viewOrigin.x, oy = viewOrigin.y, oz = viewOrigin.z;
	const size_t vlmax = __riscv_vsetvlmax_e32m1();
	vfloat32m1_t vOne = __riscv_vfmv_v_f_f32m1( 1.0f, vlmax );
	int i = 0;
	for ( ; numVerts - i >= (int)vlmax; i += (int)vlmax ) {
		RVV_CreateSpecularTextureCoordsChunk( texCoords + i, lx, ly, lz, ox, oy, oz, verts + i, vs, vOne, vlmax );
	}
	if ( i < numVerts ) {
		size_t vl = __riscv_vsetvl_e32m1( numVerts - i );
		RVV_CreateSpecularTextureCoordsChunk( texCoords + i, lx, ly, lz, ox, oy, oz, verts + i, vs, vOne, vl );
	}
}

int VPCALL idSIMD_RVV::CreateShadowCache( idVec4 *vertexCache, int *vertRemap, const idVec3 &lightOrigin, const idDrawVert *verts, const int numVerts ) {
	const float lx = lightOrigin[0], ly = lightOrigin[1], lz = lightOrigin[2];
	const ptrdiff_t in_stride = (ptrdiff_t)sizeof( idDrawVert );
	const ptrdiff_t out_stride = (ptrdiff_t)sizeof( idVec4 ) * 2;
	const size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t ones = __riscv_vfmv_v_f_f32m4( 1.0f, vlmax );
	vfloat32m4_t zeros = __riscv_vfmv_v_f_f32m4( 0.0f, vlmax );
	vint32m4_t lane2 = __riscv_vreinterpret_v_u32m4_i32m4( __riscv_vsll_vx_u32m4( __riscv_vid_v_u32m4( vlmax ), 1, vlmax ) );
	int outVerts = 0;
	int i = 0;
	for ( ; numVerts - i >= (int)vlmax; i += (int)vlmax ) {
		vint32m4_t vr = __riscv_vle32_v_i32m4( vertRemap + i, vlmax );
		vbool8_t act = __riscv_vmseq_vx_i32m4_b8( vr, 0, vlmax );
		const unsigned long nact = __riscv_vcpop_m_b8( act, vlmax );
		if ( nact == 0u ) {
			continue;
		}
		if ( nact == vlmax ) {
			// All vertices in this chunk are active -> pure vector transform + strided store.
			const idDrawVert *s = verts + i;
			float *vf = vertexCache[outVerts].ToFloatPtr();
			vfloat32m4_t c = __riscv_vlse32_v_f32m4( RVV_DrawVertXYZPtr( s, 0 ), in_stride, vlmax );
			__riscv_vsse32_v_f32m4( vf + 0, out_stride, c, vlmax );
			__riscv_vsse32_v_f32m4( vf + 4, out_stride, __riscv_vfsub_vf_f32m4( c, lx, vlmax ), vlmax );
			c = __riscv_vlse32_v_f32m4( RVV_DrawVertXYZPtr( s, 1 ), in_stride, vlmax );
			__riscv_vsse32_v_f32m4( vf + 1, out_stride, c, vlmax );
			__riscv_vsse32_v_f32m4( vf + 5, out_stride, __riscv_vfsub_vf_f32m4( c, ly, vlmax ), vlmax );
			c = __riscv_vlse32_v_f32m4( RVV_DrawVertXYZPtr( s, 2 ), in_stride, vlmax );
			__riscv_vsse32_v_f32m4( vf + 2, out_stride, c, vlmax );
			__riscv_vsse32_v_f32m4( vf + 6, out_stride, __riscv_vfsub_vf_f32m4( c, lz, vlmax ), vlmax );
			__riscv_vsse32_v_f32m4( vf + 3, out_stride, ones, vlmax );
			__riscv_vsse32_v_f32m4( vf + 7, out_stride, zeros, vlmax );
			__riscv_vse32_v_i32m4( vertRemap + i, __riscv_vadd_vx_i32m4( lane2, outVerts, vlmax ), vlmax );
			outVerts += (int)( vlmax * 2u );
			continue;
		}
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
		for ( size_t t = 0; t < vlmax; t++ ) {
			const int idx = i + (int)t;
			if ( vertRemap[idx] ) {
				continue;
			}
			const float *v = verts[idx].xyz.ToFloatPtr();
			float *dst = vertexCache[outVerts].ToFloatPtr();
			dst[0] = v[0];
			dst[1] = v[1];
			dst[2] = v[2];
			dst[3] = 1.0f;
			dst[4] = v[0] - lx;
			dst[5] = v[1] - ly;
			dst[6] = v[2] - lz;
			dst[7] = 0.0f;
			vertRemap[idx] = outVerts;
			outVerts += 2;
		}
	}
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
	for ( ; i < numVerts; i++ ) {
		if ( vertRemap[i] ) {
			continue;
		}
		const float *v = verts[i].xyz.ToFloatPtr();
		float *dst = vertexCache[outVerts].ToFloatPtr();
		dst[0] = v[0];
		dst[1] = v[1];
		dst[2] = v[2];
		dst[3] = 1.0f;
		dst[4] = v[0] - lx;
		dst[5] = v[1] - ly;
		dst[6] = v[2] - lz;
		dst[7] = 0.0f;
		vertRemap[i] = outVerts;
		outVerts += 2;
	}
	return outVerts;
}

void VPCALL idSIMD_RVV::UpSamplePCMTo44kHz( float *dest, const short *src, const int numSamples, const int kHz, const int numChannels ) {
	const size_t vlmax = __riscv_vsetvlmax_e16m2();
	if ( kHz == 11025 ) {
		if ( numChannels == 1 ) {
			int i = 0;
			for ( ; numSamples - i >= (int)vlmax; i += (int)vlmax ) {
				vint16m2_t vs = __riscv_vle16_v_i16m2( src + i, vlmax );
				vfloat32m4_t vf = __riscv_vfwcvt_f_x_v_f32m4( vs, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*4 + 0, 4 * sizeof( float ), vf, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*4 + 1, 4 * sizeof( float ), vf, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*4 + 2, 4 * sizeof( float ), vf, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*4 + 3, 4 * sizeof( float ), vf, vlmax );
			}
			if ( i < numSamples ) {
				size_t vl = __riscv_vsetvl_e16m2( numSamples - i );
				vint16m2_t vs = __riscv_vle16_v_i16m2( src + i, vl );
				vfloat32m4_t vf = __riscv_vfwcvt_f_x_v_f32m4( vs, vl );
				__riscv_vsse32_v_f32m4( dest + i*4 + 0, 4 * sizeof( float ), vf, vl );
				__riscv_vsse32_v_f32m4( dest + i*4 + 1, 4 * sizeof( float ), vf, vl );
				__riscv_vsse32_v_f32m4( dest + i*4 + 2, 4 * sizeof( float ), vf, vl );
				__riscv_vsse32_v_f32m4( dest + i*4 + 3, 4 * sizeof( float ), vf, vl );
			}
		} else {
			int i = 0;
			int pairs = numSamples >> 1;
			for ( ; pairs - i >= (int)vlmax; i += (int)vlmax ) {
				vint16m2_t vL = __riscv_vlse16_v_i16m2( src + 2*i + 0, 2 * sizeof( int16_t ), vlmax );
				vint16m2_t vR = __riscv_vlse16_v_i16m2( src + 2*i + 1, 2 * sizeof( int16_t ), vlmax );
				vfloat32m4_t vLf = __riscv_vfwcvt_f_x_v_f32m4( vL, vlmax );
				vfloat32m4_t vRf = __riscv_vfwcvt_f_x_v_f32m4( vR, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 0, 8 * sizeof( float ), vLf, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 2, 8 * sizeof( float ), vLf, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 4, 8 * sizeof( float ), vLf, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 6, 8 * sizeof( float ), vLf, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 1, 8 * sizeof( float ), vRf, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 3, 8 * sizeof( float ), vRf, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 5, 8 * sizeof( float ), vRf, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 7, 8 * sizeof( float ), vRf, vlmax );
			}
			if ( i < pairs ) {
				size_t vl = __riscv_vsetvl_e16m2( pairs - i );
				vint16m2_t vL = __riscv_vlse16_v_i16m2( src + 2*i + 0, 2 * sizeof( int16_t ), vl );
				vint16m2_t vR = __riscv_vlse16_v_i16m2( src + 2*i + 1, 2 * sizeof( int16_t ), vl );
				vfloat32m4_t vLf = __riscv_vfwcvt_f_x_v_f32m4( vL, vl );
				vfloat32m4_t vRf = __riscv_vfwcvt_f_x_v_f32m4( vR, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 0, 8 * sizeof( float ), vLf, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 2, 8 * sizeof( float ), vLf, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 4, 8 * sizeof( float ), vLf, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 6, 8 * sizeof( float ), vLf, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 1, 8 * sizeof( float ), vRf, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 3, 8 * sizeof( float ), vRf, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 5, 8 * sizeof( float ), vRf, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 7, 8 * sizeof( float ), vRf, vl );
			}
		}
	} else if ( kHz == 22050 ) {
		if ( numChannels == 1 ) {
			int i = 0;
			for ( ; numSamples - i >= (int)vlmax; i += (int)vlmax ) {
				vint16m2_t vs = __riscv_vle16_v_i16m2( src + i, vlmax );
				vfloat32m4_t vf = __riscv_vfwcvt_f_x_v_f32m4( vs, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*2 + 0, 2 * sizeof( float ), vf, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*2 + 1, 2 * sizeof( float ), vf, vlmax );
			}
			if ( i < numSamples ) {
				size_t vl = __riscv_vsetvl_e16m2( numSamples - i );
				vint16m2_t vs = __riscv_vle16_v_i16m2( src + i, vl );
				vfloat32m4_t vf = __riscv_vfwcvt_f_x_v_f32m4( vs, vl );
				__riscv_vsse32_v_f32m4( dest + i*2 + 0, 2 * sizeof( float ), vf, vl );
				__riscv_vsse32_v_f32m4( dest + i*2 + 1, 2 * sizeof( float ), vf, vl );
			}
		} else {
			int i = 0;
			int pairs = numSamples >> 1;
			for ( ; pairs - i >= (int)vlmax; i += (int)vlmax ) {
				vint16m2_t vL = __riscv_vlse16_v_i16m2( src + 2*i + 0, 2 * sizeof( int16_t ), vlmax );
				vint16m2_t vR = __riscv_vlse16_v_i16m2( src + 2*i + 1, 2 * sizeof( int16_t ), vlmax );
				vfloat32m4_t vLf = __riscv_vfwcvt_f_x_v_f32m4( vL, vlmax );
				vfloat32m4_t vRf = __riscv_vfwcvt_f_x_v_f32m4( vR, vlmax );
				__riscv_vsse32_v_f32m4( dest + 4*i + 0, 4 * sizeof( float ), vLf, vlmax );
				__riscv_vsse32_v_f32m4( dest + 4*i + 2, 4 * sizeof( float ), vLf, vlmax );
				__riscv_vsse32_v_f32m4( dest + 4*i + 1, 4 * sizeof( float ), vRf, vlmax );
				__riscv_vsse32_v_f32m4( dest + 4*i + 3, 4 * sizeof( float ), vRf, vlmax );
			}
			if ( i < pairs ) {
				size_t vl = __riscv_vsetvl_e16m2( pairs - i );
				vint16m2_t vL = __riscv_vlse16_v_i16m2( src + 2*i + 0, 2 * sizeof( int16_t ), vl );
				vint16m2_t vR = __riscv_vlse16_v_i16m2( src + 2*i + 1, 2 * sizeof( int16_t ), vl );
				vfloat32m4_t vLf = __riscv_vfwcvt_f_x_v_f32m4( vL, vl );
				vfloat32m4_t vRf = __riscv_vfwcvt_f_x_v_f32m4( vR, vl );
				__riscv_vsse32_v_f32m4( dest + 4*i + 0, 4 * sizeof( float ), vLf, vl );
				__riscv_vsse32_v_f32m4( dest + 4*i + 2, 4 * sizeof( float ), vLf, vl );
				__riscv_vsse32_v_f32m4( dest + 4*i + 1, 4 * sizeof( float ), vRf, vl );
				__riscv_vsse32_v_f32m4( dest + 4*i + 3, 4 * sizeof( float ), vRf, vl );
			}
		}
	} else if ( kHz == 44100 ) {
		int i = 0;
		for ( ; numSamples - i >= (int)vlmax; i += (int)vlmax ) {
			vint16m2_t vs = __riscv_vle16_v_i16m2( src + i, vlmax );
			vfloat32m4_t vf = __riscv_vfwcvt_f_x_v_f32m4( vs, vlmax );
			__riscv_vse32_v_f32m4( dest + i, vf, vlmax );
		}
		if ( i < numSamples ) {
			size_t vl = __riscv_vsetvl_e16m2( numSamples - i );
			vint16m2_t vs = __riscv_vle16_v_i16m2( src + i, vl );
			vfloat32m4_t vf = __riscv_vfwcvt_f_x_v_f32m4( vs, vl );
			__riscv_vse32_v_f32m4( dest + i, vf, vl );
		}
	} else {
		assert( 0 );
	}
}

void VPCALL idSIMD_RVV::UpSampleOGGTo44kHz( float *dest, const float * const *ogg, const int numSamples, const int kHz, const int numChannels ) {
	static const float SCALE = 32768.0f;
	const size_t vlmax = __riscv_vsetvlmax_e32m4();

	if ( kHz == 11025 ) {
		if ( numChannels == 1 ) {
			int i = 0;
			for ( ; numSamples - i >= (int)vlmax; i += (int)vlmax ) {
				vfloat32m4_t vf = __riscv_vle32_v_f32m4( ogg[0] + i, vlmax );
				vf = __riscv_vfmul_vf_f32m4( vf, SCALE, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*4 + 0, 4 * sizeof( float ), vf, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*4 + 1, 4 * sizeof( float ), vf, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*4 + 2, 4 * sizeof( float ), vf, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*4 + 3, 4 * sizeof( float ), vf, vlmax );
			}
			if ( i < numSamples ) {
				size_t vl = __riscv_vsetvl_e32m4( numSamples - i );
				vfloat32m4_t vf = __riscv_vle32_v_f32m4( ogg[0] + i, vl );
				vf = __riscv_vfmul_vf_f32m4( vf, SCALE, vl );
				__riscv_vsse32_v_f32m4( dest + i*4 + 0, 4 * sizeof( float ), vf, vl );
				__riscv_vsse32_v_f32m4( dest + i*4 + 1, 4 * sizeof( float ), vf, vl );
				__riscv_vsse32_v_f32m4( dest + i*4 + 2, 4 * sizeof( float ), vf, vl );
				__riscv_vsse32_v_f32m4( dest + i*4 + 3, 4 * sizeof( float ), vf, vl );
			}
		} else {
			int i = 0;
			int pairs = numSamples >> 1;
			for ( ; pairs - i >= (int)vlmax; i += (int)vlmax ) {
				vfloat32m4_t vL = __riscv_vle32_v_f32m4( ogg[0] + i, vlmax );
				vfloat32m4_t vR = __riscv_vle32_v_f32m4( ogg[1] + i, vlmax );
				vL = __riscv_vfmul_vf_f32m4( vL, SCALE, vlmax );
				vR = __riscv_vfmul_vf_f32m4( vR, SCALE, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 0, 8 * sizeof( float ), vL, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 2, 8 * sizeof( float ), vL, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 4, 8 * sizeof( float ), vL, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 6, 8 * sizeof( float ), vL, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 1, 8 * sizeof( float ), vR, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 3, 8 * sizeof( float ), vR, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 5, 8 * sizeof( float ), vR, vlmax );
				__riscv_vsse32_v_f32m4( dest + 8*i + 7, 8 * sizeof( float ), vR, vlmax );
			}
			if ( i < pairs ) {
				size_t vl = __riscv_vsetvl_e32m4( pairs - i );
				vfloat32m4_t vL = __riscv_vle32_v_f32m4( ogg[0] + i, vl );
				vfloat32m4_t vR = __riscv_vle32_v_f32m4( ogg[1] + i, vl );
				vL = __riscv_vfmul_vf_f32m4( vL, SCALE, vl );
				vR = __riscv_vfmul_vf_f32m4( vR, SCALE, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 0, 8 * sizeof( float ), vL, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 2, 8 * sizeof( float ), vL, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 4, 8 * sizeof( float ), vL, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 6, 8 * sizeof( float ), vL, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 1, 8 * sizeof( float ), vR, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 3, 8 * sizeof( float ), vR, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 5, 8 * sizeof( float ), vR, vl );
				__riscv_vsse32_v_f32m4( dest + 8*i + 7, 8 * sizeof( float ), vR, vl );
			}
		}
	} else if ( kHz == 22050 ) {
		if ( numChannels == 1 ) {
			int i = 0;
			for ( ; numSamples - i >= (int)vlmax; i += (int)vlmax ) {
				vfloat32m4_t vf = __riscv_vle32_v_f32m4( ogg[0] + i, vlmax );
				vf = __riscv_vfmul_vf_f32m4( vf, SCALE, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*2 + 0, 2 * sizeof( float ), vf, vlmax );
				__riscv_vsse32_v_f32m4( dest + i*2 + 1, 2 * sizeof( float ), vf, vlmax );
			}
			if ( i < numSamples ) {
				size_t vl = __riscv_vsetvl_e32m4( numSamples - i );
				vfloat32m4_t vf = __riscv_vle32_v_f32m4( ogg[0] + i, vl );
				vf = __riscv_vfmul_vf_f32m4( vf, SCALE, vl );
				__riscv_vsse32_v_f32m4( dest + i*2 + 0, 2 * sizeof( float ), vf, vl );
				__riscv_vsse32_v_f32m4( dest + i*2 + 1, 2 * sizeof( float ), vf, vl );
			}
		} else {
			int i = 0;
			int pairs = numSamples >> 1;
			for ( ; pairs - i >= (int)vlmax; i += (int)vlmax ) {
				vfloat32m4_t vL = __riscv_vle32_v_f32m4( ogg[0] + i, vlmax );
				vfloat32m4_t vR = __riscv_vle32_v_f32m4( ogg[1] + i, vlmax );
				vL = __riscv_vfmul_vf_f32m4( vL, SCALE, vlmax );
				vR = __riscv_vfmul_vf_f32m4( vR, SCALE, vlmax );
				__riscv_vsse32_v_f32m4( dest + 4*i + 0, 4 * sizeof( float ), vL, vlmax );
				__riscv_vsse32_v_f32m4( dest + 4*i + 2, 4 * sizeof( float ), vL, vlmax );
				__riscv_vsse32_v_f32m4( dest + 4*i + 1, 4 * sizeof( float ), vR, vlmax );
				__riscv_vsse32_v_f32m4( dest + 4*i + 3, 4 * sizeof( float ), vR, vlmax );
			}
			if ( i < pairs ) {
				size_t vl = __riscv_vsetvl_e32m4( pairs - i );
				vfloat32m4_t vL = __riscv_vle32_v_f32m4( ogg[0] + i, vl );
				vfloat32m4_t vR = __riscv_vle32_v_f32m4( ogg[1] + i, vl );
				vL = __riscv_vfmul_vf_f32m4( vL, SCALE, vl );
				vR = __riscv_vfmul_vf_f32m4( vR, SCALE, vl );
				__riscv_vsse32_v_f32m4( dest + 4*i + 0, 4 * sizeof( float ), vL, vl );
				__riscv_vsse32_v_f32m4( dest + 4*i + 2, 4 * sizeof( float ), vL, vl );
				__riscv_vsse32_v_f32m4( dest + 4*i + 1, 4 * sizeof( float ), vR, vl );
				__riscv_vsse32_v_f32m4( dest + 4*i + 3, 4 * sizeof( float ), vR, vl );
			}
		}
	} else if ( kHz == 44100 ) {
		if ( numChannels == 1 ) {
			int i = 0;
			for ( ; numSamples - i >= (int)vlmax; i += (int)vlmax ) {
				vfloat32m4_t vf = __riscv_vle32_v_f32m4( ogg[0] + i, vlmax );
				vf = __riscv_vfmul_vf_f32m4( vf, SCALE, vlmax );
				__riscv_vse32_v_f32m4( dest + i, vf, vlmax );
			}
			if ( i < numSamples ) {
				size_t vl = __riscv_vsetvl_e32m4( numSamples - i );
				vfloat32m4_t vf = __riscv_vle32_v_f32m4( ogg[0] + i, vl );
				vf = __riscv_vfmul_vf_f32m4( vf, SCALE, vl );
				__riscv_vse32_v_f32m4( dest + i, vf, vl );
			}
		} else {
			int i = 0;
			int pairs = numSamples >> 1;
			for ( ; pairs - i >= (int)vlmax; i += (int)vlmax ) {
				vfloat32m4_t vL = __riscv_vle32_v_f32m4( ogg[0] + i, vlmax );
				vfloat32m4_t vR = __riscv_vle32_v_f32m4( ogg[1] + i, vlmax );
				vL = __riscv_vfmul_vf_f32m4( vL, SCALE, vlmax );
				vR = __riscv_vfmul_vf_f32m4( vR, SCALE, vlmax );
				__riscv_vsse32_v_f32m4( dest + 2*i + 0, 2 * sizeof( float ), vL, vlmax );
				__riscv_vsse32_v_f32m4( dest + 2*i + 1, 2 * sizeof( float ), vR, vlmax );
			}
			if ( i < pairs ) {
				size_t vl = __riscv_vsetvl_e32m4( pairs - i );
				vfloat32m4_t vL = __riscv_vle32_v_f32m4( ogg[0] + i, vl );
				vfloat32m4_t vR = __riscv_vle32_v_f32m4( ogg[1] + i, vl );
				vL = __riscv_vfmul_vf_f32m4( vL, SCALE, vl );
				vR = __riscv_vfmul_vf_f32m4( vR, SCALE, vl );
				__riscv_vsse32_v_f32m4( dest + 2*i + 0, 2 * sizeof( float ), vL, vl );
				__riscv_vsse32_v_f32m4( dest + 2*i + 1, 2 * sizeof( float ), vR, vl );
			}
		}
	} else {
		assert( 0 );
	}
}

void VPCALL idSIMD_RVV::MixSoundSixSpeakerMono( float *mixBuffer, const float *samples, const int numSamples, const float lastV[6], const float currentV[6] ) {
	float sL0 = lastV[0];
	float sL1 = lastV[1];
	float sL2 = lastV[2];
	float sL3 = lastV[3];
	float sL4 = lastV[4];
	float sL5 = lastV[5];
	float incL0 = ( currentV[0] - lastV[0] ) / (float)MIXBUFFER_SAMPLES;
	float incL1 = ( currentV[1] - lastV[1] ) / (float)MIXBUFFER_SAMPLES;
	float incL2 = ( currentV[2] - lastV[2] ) / (float)MIXBUFFER_SAMPLES;
	float incL3 = ( currentV[3] - lastV[3] ) / (float)MIXBUFFER_SAMPLES;
	float incL4 = ( currentV[4] - lastV[4] ) / (float)MIXBUFFER_SAMPLES;
	float incL5 = ( currentV[5] - lastV[5] ) / (float)MIXBUFFER_SAMPLES;
	assert( numSamples == MIXBUFFER_SAMPLES );
	const ptrdiff_t s6 = (ptrdiff_t)( 6 * sizeof( float ) );
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	vfloat32m2_t lane_f = __riscv_vfcvt_f_xu_v_f32m2( __riscv_vid_v_u32m2( vlmax ), vlmax );
	int j = 0;
	for ( ; MIXBUFFER_SAMPLES - j >= (int)vlmax; j += (int)vlmax ) {
		vfloat32m2_t idx_f = __riscv_vfadd_vf_f32m2( lane_f, (float)j, vlmax );
		vfloat32m2_t vol0 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL0, vlmax ), sL0, vlmax );
		vfloat32m2_t vol1 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL1, vlmax ), sL1, vlmax );
		vfloat32m2_t vol2 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL2, vlmax ), sL2, vlmax );
		vfloat32m2_t vol3 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL3, vlmax ), sL3, vlmax );
		vfloat32m2_t vol4 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL4, vlmax ), sL4, vlmax );
		vfloat32m2_t vol5 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL5, vlmax ), sL5, vlmax );
		vfloat32m2_t s = __riscv_vle32_v_f32m2( samples + j, vlmax );
		vfloat32m2_t m0 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 0, s6, vlmax );
		vfloat32m2_t m1 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 1, s6, vlmax );
		vfloat32m2_t m2 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 2, s6, vlmax );
		vfloat32m2_t m3 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 3, s6, vlmax );
		vfloat32m2_t m4 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 4, s6, vlmax );
		vfloat32m2_t m5 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 5, s6, vlmax );
		m0 = __riscv_vfmacc_vv_f32m2( m0, s, vol0, vlmax );
		m1 = __riscv_vfmacc_vv_f32m2( m1, s, vol1, vlmax );
		m2 = __riscv_vfmacc_vv_f32m2( m2, s, vol2, vlmax );
		m3 = __riscv_vfmacc_vv_f32m2( m3, s, vol3, vlmax );
		m4 = __riscv_vfmacc_vv_f32m2( m4, s, vol4, vlmax );
		m5 = __riscv_vfmacc_vv_f32m2( m5, s, vol5, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 0, s6, m0, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 1, s6, m1, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 2, s6, m2, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 3, s6, m3, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 4, s6, m4, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 5, s6, m5, vlmax );
	}
#if !defined( __riscv_v_fixed_vlen ) || ( ( 4096 % ( __riscv_v_fixed_vlen / 16 ) ) != 0 )
	if ( j < MIXBUFFER_SAMPLES ) {
		size_t vl = __riscv_vsetvl_e32m2( MIXBUFFER_SAMPLES - j );
		vfloat32m2_t idx_f = __riscv_vfadd_vf_f32m2( lane_f, (float)j, vl );
		vfloat32m2_t vol0 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL0, vl ), sL0, vl );
		vfloat32m2_t vol1 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL1, vl ), sL1, vl );
		vfloat32m2_t vol2 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL2, vl ), sL2, vl );
		vfloat32m2_t vol3 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL3, vl ), sL3, vl );
		vfloat32m2_t vol4 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL4, vl ), sL4, vl );
		vfloat32m2_t vol5 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL5, vl ), sL5, vl );
		vfloat32m2_t s = __riscv_vle32_v_f32m2( samples + j, vl );
		vfloat32m2_t m0 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 0, s6, vl );
		vfloat32m2_t m1 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 1, s6, vl );
		vfloat32m2_t m2 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 2, s6, vl );
		vfloat32m2_t m3 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 3, s6, vl );
		vfloat32m2_t m4 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 4, s6, vl );
		vfloat32m2_t m5 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 5, s6, vl );
		m0 = __riscv_vfmacc_vv_f32m2( m0, s, vol0, vl );
		m1 = __riscv_vfmacc_vv_f32m2( m1, s, vol1, vl );
		m2 = __riscv_vfmacc_vv_f32m2( m2, s, vol2, vl );
		m3 = __riscv_vfmacc_vv_f32m2( m3, s, vol3, vl );
		m4 = __riscv_vfmacc_vv_f32m2( m4, s, vol4, vl );
		m5 = __riscv_vfmacc_vv_f32m2( m5, s, vol5, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 0, s6, m0, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 1, s6, m1, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 2, s6, m2, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 3, s6, m3, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 4, s6, m4, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 5, s6, m5, vl );
	}
#endif
}

void VPCALL idSIMD_RVV::MixSoundSixSpeakerStereo( float *mixBuffer, const float *samples, const int numSamples, const float lastV[6], const float currentV[6] ) {
	float sL0 = lastV[0];
	float sL1 = lastV[1];
	float sL2 = lastV[2];
	float sL3 = lastV[3];
	float sL4 = lastV[4];
	float sL5 = lastV[5];
	float incL0 = ( currentV[0] - lastV[0] ) / (float)MIXBUFFER_SAMPLES;
	float incL1 = ( currentV[1] - lastV[1] ) / (float)MIXBUFFER_SAMPLES;
	float incL2 = ( currentV[2] - lastV[2] ) / (float)MIXBUFFER_SAMPLES;
	float incL3 = ( currentV[3] - lastV[3] ) / (float)MIXBUFFER_SAMPLES;
	float incL4 = ( currentV[4] - lastV[4] ) / (float)MIXBUFFER_SAMPLES;
	float incL5 = ( currentV[5] - lastV[5] ) / (float)MIXBUFFER_SAMPLES;
	assert( numSamples == MIXBUFFER_SAMPLES );
	const ptrdiff_t s6 = (ptrdiff_t)( 6 * sizeof( float ) );
	const size_t vlmax = __riscv_vsetvlmax_e32m2();
	vfloat32m2_t lane_f = __riscv_vfcvt_f_xu_v_f32m2( __riscv_vid_v_u32m2( vlmax ), vlmax );
	int j = 0;
	for ( ; MIXBUFFER_SAMPLES - j >= (int)vlmax; j += (int)vlmax ) {
		vfloat32m2_t idx_f = __riscv_vfadd_vf_f32m2( lane_f, (float)j, vlmax );
		vfloat32m2_t vol0 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL0, vlmax ), sL0, vlmax );
		vfloat32m2_t vol1 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL1, vlmax ), sL1, vlmax );
		vfloat32m2_t vol2 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL2, vlmax ), sL2, vlmax );
		vfloat32m2_t vol3 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL3, vlmax ), sL3, vlmax );
		vfloat32m2_t vol4 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL4, vlmax ), sL4, vlmax );
		vfloat32m2_t vol5 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL5, vlmax ), sL5, vlmax );
		/* interleaved stereo source: stride 2 so left (s0) and right (s1) stay disjoint
		 * (the mix buffer below is already correctly 6-strided). */
		vfloat32m2_t s0 = __riscv_vlse32_v_f32m2( samples + j * 2, 2 * sizeof( float ), vlmax );
		vfloat32m2_t s1 = __riscv_vlse32_v_f32m2( samples + j * 2 + 1, 2 * sizeof( float ), vlmax );
		vfloat32m2_t m0 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 0, s6, vlmax );
		vfloat32m2_t m1 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 1, s6, vlmax );
		vfloat32m2_t m2 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 2, s6, vlmax );
		vfloat32m2_t m3 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 3, s6, vlmax );
		vfloat32m2_t m4 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 4, s6, vlmax );
		vfloat32m2_t m5 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 5, s6, vlmax );
		m0 = __riscv_vfmacc_vv_f32m2( m0, s0, vol0, vlmax );
		m1 = __riscv_vfmacc_vv_f32m2( m1, s1, vol1, vlmax );
		m2 = __riscv_vfmacc_vv_f32m2( m2, s0, vol2, vlmax );
		m3 = __riscv_vfmacc_vv_f32m2( m3, s0, vol3, vlmax );
		m4 = __riscv_vfmacc_vv_f32m2( m4, s0, vol4, vlmax );
		m5 = __riscv_vfmacc_vv_f32m2( m5, s1, vol5, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 0, s6, m0, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 1, s6, m1, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 2, s6, m2, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 3, s6, m3, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 4, s6, m4, vlmax );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 5, s6, m5, vlmax );
	}
#if !defined( __riscv_v_fixed_vlen ) || ( ( 4096 % ( __riscv_v_fixed_vlen / 16 ) ) != 0 )
	if ( j < MIXBUFFER_SAMPLES ) {
		size_t vl = __riscv_vsetvl_e32m2( MIXBUFFER_SAMPLES - j );
		vfloat32m2_t idx_f = __riscv_vfadd_vf_f32m2( lane_f, (float)j, vl );
		vfloat32m2_t vol0 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL0, vl ), sL0, vl );
		vfloat32m2_t vol1 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL1, vl ), sL1, vl );
		vfloat32m2_t vol2 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL2, vl ), sL2, vl );
		vfloat32m2_t vol3 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL3, vl ), sL3, vl );
		vfloat32m2_t vol4 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL4, vl ), sL4, vl );
		vfloat32m2_t vol5 = __riscv_vfadd_vf_f32m2( __riscv_vfmul_vf_f32m2( idx_f, incL5, vl ), sL5, vl );
		vfloat32m2_t s0 = __riscv_vlse32_v_f32m2( samples + j * 2, 2 * sizeof( float ), vl );
		vfloat32m2_t s1 = __riscv_vlse32_v_f32m2( samples + j * 2 + 1, 2 * sizeof( float ), vl );
		vfloat32m2_t m0 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 0, s6, vl );
		vfloat32m2_t m1 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 1, s6, vl );
		vfloat32m2_t m2 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 2, s6, vl );
		vfloat32m2_t m3 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 3, s6, vl );
		vfloat32m2_t m4 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 4, s6, vl );
		vfloat32m2_t m5 = __riscv_vlse32_v_f32m2( mixBuffer + j * 6 + 5, s6, vl );
		m0 = __riscv_vfmacc_vv_f32m2( m0, s0, vol0, vl );
		m1 = __riscv_vfmacc_vv_f32m2( m1, s1, vol1, vl );
		m2 = __riscv_vfmacc_vv_f32m2( m2, s0, vol2, vl );
		m3 = __riscv_vfmacc_vv_f32m2( m3, s0, vol3, vl );
		m4 = __riscv_vfmacc_vv_f32m2( m4, s0, vol4, vl );
		m5 = __riscv_vfmacc_vv_f32m2( m5, s1, vol5, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 0, s6, m0, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 1, s6, m1, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 2, s6, m2, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 3, s6, m3, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 4, s6, m4, vl );
		__riscv_vsse32_v_f32m2( mixBuffer + j * 6 + 5, s6, m5, vl );
	}
#endif
}
void VPCALL idSIMD_RVV::MatX_MultiplyVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) {
	int i, numRows;
	const float *mPtr, *vPtr;
	float *dstPtr;

	assert( vec.GetSize() >= mat.GetNumColumns() );
	assert( dst.GetSize() >= mat.GetNumRows() );

	mPtr = mat.ToFloatPtr();
	vPtr = vec.ToFloatPtr();
	dstPtr = dst.ToFloatPtr();
	numRows = mat.GetNumRows();
	switch( mat.GetNumColumns() ) {
		case 1: {
			const float v0 = vPtr[0];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] = mPtr[0] * v0;
				mPtr++;
			}
			break;
		}
		case 2: {
			const float v0 = vPtr[0], v1 = vPtr[1];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] = mPtr[0] * v0 + mPtr[1] * v1;
				mPtr += 2;
			}
			break;
		}
		case 3: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] = mPtr[0] * v0 + mPtr[1] * v1 + mPtr[2] * v2;
				mPtr += 3;
			}
			break;
		}
		case 4: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2], v3 = vPtr[3];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] = ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 );
				mPtr += 4;
			}
			break;
		}
		case 5: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2], v3 = vPtr[3], v4 = vPtr[4];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] = ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 ) + mPtr[4] * v4;
				mPtr += 5;
			}
			break;
		}
		case 6: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2], v3 = vPtr[3], v4 = vPtr[4], v5 = vPtr[5];
			for ( i = 0; i <= numRows - 2; i += 2 ) {
				const float *r1 = mPtr + 6;
				dstPtr[i + 0] = ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 ) + ( mPtr[4] * v4 + mPtr[5] * v5 );
				dstPtr[i + 1] = ( r1[0] * v0 + r1[1] * v1 ) + ( r1[2] * v2 + r1[3] * v3 ) + ( r1[4] * v4 + r1[5] * v5 );
				mPtr += 12;
			}
			for ( ; i < numRows; i++ ) {
				dstPtr[i] = ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 ) + ( mPtr[4] * v4 + mPtr[5] * v5 );
				mPtr += 6;
			}
			break;
		}
		default: {
			const int numColumns = mat.GetNumColumns();
			if ( numColumns < 24 ) {
				for ( i = 0; i <= numRows - 4; i += 4 ) {
					const float *r0 = mPtr;
					const float *r1 = r0 + numColumns;
					const float *r2 = r1 + numColumns;
					const float *r3 = r2 + numColumns;
					float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
					int j = 0;
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
					for ( ; j <= numColumns - 4; j += 4 ) {
						const float vj0 = vPtr[j + 0], vj1 = vPtr[j + 1], vj2 = vPtr[j + 2], vj3 = vPtr[j + 3];
						s0 += r0[j + 0] * vj0 + r0[j + 1] * vj1 + r0[j + 2] * vj2 + r0[j + 3] * vj3;
						s1 += r1[j + 0] * vj0 + r1[j + 1] * vj1 + r1[j + 2] * vj2 + r1[j + 3] * vj3;
						s2 += r2[j + 0] * vj0 + r2[j + 1] * vj1 + r2[j + 2] * vj2 + r2[j + 3] * vj3;
						s3 += r3[j + 0] * vj0 + r3[j + 1] * vj1 + r3[j + 2] * vj2 + r3[j + 3] * vj3;
					}
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
					for ( ; j < numColumns; j++ ) {
						const float vj = vPtr[j];
						s0 += r0[j] * vj;
						s1 += r1[j] * vj;
						s2 += r2[j] * vj;
						s3 += r3[j] * vj;
					}
					dstPtr[i + 0] = s0;
					dstPtr[i + 1] = s1;
					dstPtr[i + 2] = s2;
					dstPtr[i + 3] = s3;
					mPtr += 4 * numColumns;
				}
				for ( ; i < numRows; i++ ) {
					dstPtr[i] = RVV_DotScalarUnrolled( mPtr, vPtr, numColumns );
					mPtr += numColumns;
				}
			} else {
				for ( i = 0; i < numRows; i++ ) {
					dstPtr[i] = RVV_DotF32( mPtr, vPtr, numColumns );
					mPtr += numColumns;
				}
			}
			break;
		}
	}
}

void VPCALL idSIMD_RVV::MatX_MultiplyAddVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) {
	int i, numRows;
	const float *mPtr, *vPtr;
	float *dstPtr;

	assert( vec.GetSize() >= mat.GetNumColumns() );
	assert( dst.GetSize() >= mat.GetNumRows() );

	mPtr = mat.ToFloatPtr();
	vPtr = vec.ToFloatPtr();
	dstPtr = dst.ToFloatPtr();
	numRows = mat.GetNumRows();
	switch( mat.GetNumColumns() ) {
		case 1: {
			const float v0 = vPtr[0];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] += mPtr[0] * v0;
				mPtr++;
			}
			break;
		}
		case 2: {
			const float v0 = vPtr[0], v1 = vPtr[1];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] += mPtr[0] * v0 + mPtr[1] * v1;
				mPtr += 2;
			}
			break;
		}
		case 3: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] += mPtr[0] * v0 + mPtr[1] * v1 + mPtr[2] * v2;
				mPtr += 3;
			}
			break;
		}
		case 4: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2], v3 = vPtr[3];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] += ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 );
				mPtr += 4;
			}
			break;
		}
		case 5: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2], v3 = vPtr[3], v4 = vPtr[4];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] += ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 ) + mPtr[4] * v4;
				mPtr += 5;
			}
			break;
		}
		case 6: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2], v3 = vPtr[3], v4 = vPtr[4], v5 = vPtr[5];
			for ( i = 0; i <= numRows - 2; i += 2 ) {
				const float *r1 = mPtr + 6;
				dstPtr[i + 0] += ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 ) + ( mPtr[4] * v4 + mPtr[5] * v5 );
				dstPtr[i + 1] += ( r1[0] * v0 + r1[1] * v1 ) + ( r1[2] * v2 + r1[3] * v3 ) + ( r1[4] * v4 + r1[5] * v5 );
				mPtr += 12;
			}
			for ( ; i < numRows; i++ ) {
				dstPtr[i] += ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 ) + ( mPtr[4] * v4 + mPtr[5] * v5 );
				mPtr += 6;
			}
			break;
		}
		default: {
			const int numColumns = mat.GetNumColumns();
			if ( numColumns < 24 ) {
				for ( i = 0; i <= numRows - 4; i += 4 ) {
					const float *r0 = mPtr;
					const float *r1 = r0 + numColumns;
					const float *r2 = r1 + numColumns;
					const float *r3 = r2 + numColumns;
					float s0 = dstPtr[i + 0], s1 = dstPtr[i + 1], s2 = dstPtr[i + 2], s3 = dstPtr[i + 3];
					int j = 0;
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
					for ( ; j <= numColumns - 4; j += 4 ) {
						const float vj0 = vPtr[j + 0], vj1 = vPtr[j + 1], vj2 = vPtr[j + 2], vj3 = vPtr[j + 3];
						s0 += r0[j + 0] * vj0 + r0[j + 1] * vj1 + r0[j + 2] * vj2 + r0[j + 3] * vj3;
						s1 += r1[j + 0] * vj0 + r1[j + 1] * vj1 + r1[j + 2] * vj2 + r1[j + 3] * vj3;
						s2 += r2[j + 0] * vj0 + r2[j + 1] * vj1 + r2[j + 2] * vj2 + r2[j + 3] * vj3;
						s3 += r3[j + 0] * vj0 + r3[j + 1] * vj1 + r3[j + 2] * vj2 + r3[j + 3] * vj3;
					}
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
					for ( ; j < numColumns; j++ ) {
						const float vj = vPtr[j];
						s0 += r0[j] * vj;
						s1 += r1[j] * vj;
						s2 += r2[j] * vj;
						s3 += r3[j] * vj;
					}
					dstPtr[i + 0] = s0;
					dstPtr[i + 1] = s1;
					dstPtr[i + 2] = s2;
					dstPtr[i + 3] = s3;
					mPtr += 4 * numColumns;
				}
				for ( ; i < numRows; i++ ) {
					dstPtr[i] += RVV_DotScalarUnrolled( mPtr, vPtr, numColumns );
					mPtr += numColumns;
				}
			} else {
				for ( i = 0; i < numRows; i++ ) {
					dstPtr[i] += RVV_DotF32( mPtr, vPtr, numColumns );
					mPtr += numColumns;
				}
			}
			break;
		}
	}
}

void VPCALL idSIMD_RVV::MatX_MultiplySubVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) {
	int i, numRows;
	const float *mPtr, *vPtr;
	float *dstPtr;

	assert( vec.GetSize() >= mat.GetNumColumns() );
	assert( dst.GetSize() >= mat.GetNumRows() );

	mPtr = mat.ToFloatPtr();
	vPtr = vec.ToFloatPtr();
	dstPtr = dst.ToFloatPtr();
	numRows = mat.GetNumRows();
	switch( mat.GetNumColumns() ) {
		case 1: {
			const float v0 = vPtr[0];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] -= mPtr[0] * v0;
				mPtr++;
			}
			break;
		}
		case 2: {
			const float v0 = vPtr[0], v1 = vPtr[1];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] -= mPtr[0] * v0 + mPtr[1] * v1;
				mPtr += 2;
			}
			break;
		}
		case 3: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] -= mPtr[0] * v0 + mPtr[1] * v1 + mPtr[2] * v2;
				mPtr += 3;
			}
			break;
		}
		case 4: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2], v3 = vPtr[3];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] -= ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 );
				mPtr += 4;
			}
			break;
		}
		case 5: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2], v3 = vPtr[3], v4 = vPtr[4];
			for ( i = 0; i < numRows; i++ ) {
				dstPtr[i] -= ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 ) + mPtr[4] * v4;
				mPtr += 5;
			}
			break;
		}
		case 6: {
			const float v0 = vPtr[0], v1 = vPtr[1], v2 = vPtr[2], v3 = vPtr[3], v4 = vPtr[4], v5 = vPtr[5];
			for ( i = 0; i <= numRows - 2; i += 2 ) {
				const float *r1 = mPtr + 6;
				dstPtr[i + 0] -= ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 ) + ( mPtr[4] * v4 + mPtr[5] * v5 );
				dstPtr[i + 1] -= ( r1[0] * v0 + r1[1] * v1 ) + ( r1[2] * v2 + r1[3] * v3 ) + ( r1[4] * v4 + r1[5] * v5 );
				mPtr += 12;
			}
			for ( ; i < numRows; i++ ) {
				dstPtr[i] -= ( mPtr[0] * v0 + mPtr[1] * v1 ) + ( mPtr[2] * v2 + mPtr[3] * v3 ) + ( mPtr[4] * v4 + mPtr[5] * v5 );
				mPtr += 6;
			}
			break;
		}
		default: {
			const int numColumns = mat.GetNumColumns();
			if ( numColumns < 24 ) {
				for ( i = 0; i <= numRows - 4; i += 4 ) {
					const float *r0 = mPtr;
					const float *r1 = r0 + numColumns;
					const float *r2 = r1 + numColumns;
					const float *r3 = r2 + numColumns;
					float s0 = dstPtr[i + 0], s1 = dstPtr[i + 1], s2 = dstPtr[i + 2], s3 = dstPtr[i + 3];
					int j = 0;
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
					for ( ; j <= numColumns - 4; j += 4 ) {
						const float vj0 = vPtr[j + 0], vj1 = vPtr[j + 1], vj2 = vPtr[j + 2], vj3 = vPtr[j + 3];
						s0 -= r0[j + 0] * vj0 + r0[j + 1] * vj1 + r0[j + 2] * vj2 + r0[j + 3] * vj3;
						s1 -= r1[j + 0] * vj0 + r1[j + 1] * vj1 + r1[j + 2] * vj2 + r1[j + 3] * vj3;
						s2 -= r2[j + 0] * vj0 + r2[j + 1] * vj1 + r2[j + 2] * vj2 + r2[j + 3] * vj3;
						s3 -= r3[j + 0] * vj0 + r3[j + 1] * vj1 + r3[j + 2] * vj2 + r3[j + 3] * vj3;
					}
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
					for ( ; j < numColumns; j++ ) {
						const float vj = vPtr[j];
						s0 -= r0[j] * vj;
						s1 -= r1[j] * vj;
						s2 -= r2[j] * vj;
						s3 -= r3[j] * vj;
					}
					dstPtr[i + 0] = s0;
					dstPtr[i + 1] = s1;
					dstPtr[i + 2] = s2;
					dstPtr[i + 3] = s3;
					mPtr += 4 * numColumns;
				}
				for ( ; i < numRows; i++ ) {
					dstPtr[i] -= RVV_DotScalarUnrolled( mPtr, vPtr, numColumns );
					mPtr += numColumns;
				}
			} else {
				for ( i = 0; i < numRows; i++ ) {
					dstPtr[i] -= RVV_DotF32( mPtr, vPtr, numColumns );
					mPtr += numColumns;
				}
			}
			break;
		}
	}
}

template <int MODE>
static ID_INLINE void RVV_MatX_TransposeMulBody( float *dstPtr, const float *mPtr, const float *vPtr,
	const int numRows, const int numColumns ) {
	// MODE: 0 = assign (=), 1 = add (+=), -1 = sub (-=)
	if ( numColumns < 4 ) {
		for ( int j = 0; j < numColumns; j++ ) {
			const float *col = mPtr + j;
			float sum = ( MODE == 0 ) ? ( col[0] * vPtr[0] ) : dstPtr[j];
			int i = ( MODE == 0 ) ? 1 : 0;
			if ( MODE == 0 ) col += numColumns;
			if ( MODE >= 0 ) {
				for ( ; i < numRows; i++, col += numColumns ) {
					sum += col[0] * vPtr[i];
				}
			} else {
				for ( ; i < numRows; i++, col += numColumns ) {
					sum -= col[0] * vPtr[i];
				}
			}
			dstPtr[j] = sum;
		}
		return;
	}
	const size_t vl1 = __riscv_vsetvlmax_e32m1();
	if ( numColumns <= (int)vl1 ) {
		const size_t vl = __riscv_vsetvl_e32m1( numColumns );
		const float *row = mPtr;
		vfloat32m1_t acc;
		int i;
		if ( MODE == 0 ) {
			acc = __riscv_vfmul_vf_f32m1( __riscv_vle32_v_f32m1( row, vl ), vPtr[0], vl );
			row += numColumns;
			i = 1;
		} else {
			acc = __riscv_vle32_v_f32m1( dstPtr, vl );
			i = 0;
		}
		if ( MODE >= 0 ) {
			for ( ; i < numRows; i++, row += numColumns ) {
				acc = __riscv_vfmacc_vf_f32m1( acc, vPtr[i], __riscv_vle32_v_f32m1( row, vl ), vl );
			}
		} else {
			for ( ; i < numRows; i++, row += numColumns ) {
				acc = __riscv_vfmacc_vf_f32m1( acc, -vPtr[i], __riscv_vle32_v_f32m1( row, vl ), vl );
			}
		}
		__riscv_vse32_v_f32m1( dstPtr, acc, vl );
		return;
	}
	const size_t vlmax = __riscv_vsetvlmax_e32m8();
	int j = 0;
	for ( ; numColumns - j >= (int)vlmax; j += (int)vlmax ) {
		const float *row = mPtr + j;
		vfloat32m8_t acc;
		int i;
		if ( MODE == 0 ) {
			acc = __riscv_vfmul_vf_f32m8( __riscv_vle32_v_f32m8( row, vlmax ), vPtr[0], vlmax );
			row += numColumns;
			i = 1;
		} else {
			acc = __riscv_vle32_v_f32m8( dstPtr + j, vlmax );
			i = 0;
		}
		if ( MODE >= 0 ) {
			for ( ; i < numRows; i++, row += numColumns ) {
				acc = __riscv_vfmacc_vf_f32m8( acc, vPtr[i], __riscv_vle32_v_f32m8( row, vlmax ), vlmax );
			}
		} else {
			for ( ; i < numRows; i++, row += numColumns ) {
				acc = __riscv_vfmacc_vf_f32m8( acc, -vPtr[i], __riscv_vle32_v_f32m8( row, vlmax ), vlmax );
			}
		}
		__riscv_vse32_v_f32m8( dstPtr + j, acc, vlmax );
	}
	if ( j < numColumns ) {
		const size_t vl = __riscv_vsetvl_e32m8( numColumns - j );
		const float *row = mPtr + j;
		vfloat32m8_t acc;
		int i;
		if ( MODE == 0 ) {
			acc = __riscv_vfmul_vf_f32m8( __riscv_vle32_v_f32m8( row, vl ), vPtr[0], vl );
			row += numColumns;
			i = 1;
		} else {
			acc = __riscv_vle32_v_f32m8( dstPtr + j, vl );
			i = 0;
		}
		if ( MODE >= 0 ) {
			for ( ; i < numRows; i++, row += numColumns ) {
				acc = __riscv_vfmacc_vf_f32m8( acc, vPtr[i], __riscv_vle32_v_f32m8( row, vl ), vl );
			}
		} else {
			for ( ; i < numRows; i++, row += numColumns ) {
				acc = __riscv_vfmacc_vf_f32m8( acc, -vPtr[i], __riscv_vle32_v_f32m8( row, vl ), vl );
			}
		}
		__riscv_vse32_v_f32m8( dstPtr + j, acc, vl );
	}
}

void VPCALL idSIMD_RVV::MatX_TransposeMultiplyVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) {
	const int numRows = mat.GetNumRows();
	const int numColumns = mat.GetNumColumns();
	assert( vec.GetSize() >= numRows );
	assert( dst.GetSize() >= numColumns );
	if ( numRows <= 0 || numColumns <= 0 ) {
		return;
	}
	RVV_MatX_TransposeMulBody<0>( dst.ToFloatPtr(), mat.ToFloatPtr(), vec.ToFloatPtr(), numRows, numColumns );
}

void VPCALL idSIMD_RVV::MatX_TransposeMultiplyAddVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) {
	const int numRows = mat.GetNumRows();
	const int numColumns = mat.GetNumColumns();
	assert( vec.GetSize() >= numRows );
	assert( dst.GetSize() >= numColumns );
	if ( numRows <= 0 || numColumns <= 0 ) {
		return;
	}
	RVV_MatX_TransposeMulBody<1>( dst.ToFloatPtr(), mat.ToFloatPtr(), vec.ToFloatPtr(), numRows, numColumns );
}

void VPCALL idSIMD_RVV::MatX_TransposeMultiplySubVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) {
	const int numRows = mat.GetNumRows();
	const int numColumns = mat.GetNumColumns();
	assert( vec.GetSize() >= numRows );
	assert( dst.GetSize() >= numColumns );
	if ( numRows <= 0 || numColumns <= 0 ) {
		return;
	}
	RVV_MatX_TransposeMulBody<-1>( dst.ToFloatPtr(), mat.ToFloatPtr(), vec.ToFloatPtr(), numRows, numColumns );
}

void VPCALL idSIMD_RVV::MatX_MultiplyMatX( idMatX &dst, const idMatX &m1, const idMatX &m2 ) {
	int i, j, k, l;
	float *dstPtr;
	const float *m1Ptr, *m2Ptr;

	assert( m1.GetNumColumns() == m2.GetNumRows() );

	dstPtr = dst.ToFloatPtr();
	m1Ptr = m1.ToFloatPtr();
	m2Ptr = m2.ToFloatPtr();
	k = m1.GetNumRows();
	l = m2.GetNumColumns();

	switch( m1.GetNumColumns() ) {
		case 1: {
			if ( l == 6 ) {
				for ( i = 0; i < k; i++ ) {		// Nx1 * 1x6
					*dstPtr++ = m1Ptr[i] * m2Ptr[0];
					*dstPtr++ = m1Ptr[i] * m2Ptr[1];
					*dstPtr++ = m1Ptr[i] * m2Ptr[2];
					*dstPtr++ = m1Ptr[i] * m2Ptr[3];
					*dstPtr++ = m1Ptr[i] * m2Ptr[4];
					*dstPtr++ = m1Ptr[i] * m2Ptr[5];
				}
				return;
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0];
					m2Ptr++;
				}
				m1Ptr++;
			}
			break;
		}
		case 2: {
			if ( l == 6 ) {
				for ( i = 0; i < k; i++ ) {		// Nx2 * 2x6
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[1] * m2Ptr[6];
					*dstPtr++ = m1Ptr[0] * m2Ptr[1] + m1Ptr[1] * m2Ptr[7];
					*dstPtr++ = m1Ptr[0] * m2Ptr[2] + m1Ptr[1] * m2Ptr[8];
					*dstPtr++ = m1Ptr[0] * m2Ptr[3] + m1Ptr[1] * m2Ptr[9];
					*dstPtr++ = m1Ptr[0] * m2Ptr[4] + m1Ptr[1] * m2Ptr[10];
					*dstPtr++ = m1Ptr[0] * m2Ptr[5] + m1Ptr[1] * m2Ptr[11];
					m1Ptr += 2;
				}
				return;
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[1] * m2Ptr[l];
					m2Ptr++;
				}
				m1Ptr += 2;
			}
			break;
		}
		case 3: {
			if ( l == 6 ) {
				for ( i = 0; i < k; i++ ) {		// Nx3 * 3x6
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[1] * m2Ptr[6] + m1Ptr[2] * m2Ptr[12];
					*dstPtr++ = m1Ptr[0] * m2Ptr[1] + m1Ptr[1] * m2Ptr[7] + m1Ptr[2] * m2Ptr[13];
					*dstPtr++ = m1Ptr[0] * m2Ptr[2] + m1Ptr[1] * m2Ptr[8] + m1Ptr[2] * m2Ptr[14];
					*dstPtr++ = m1Ptr[0] * m2Ptr[3] + m1Ptr[1] * m2Ptr[9] + m1Ptr[2] * m2Ptr[15];
					*dstPtr++ = m1Ptr[0] * m2Ptr[4] + m1Ptr[1] * m2Ptr[10] + m1Ptr[2] * m2Ptr[16];
					*dstPtr++ = m1Ptr[0] * m2Ptr[5] + m1Ptr[1] * m2Ptr[11] + m1Ptr[2] * m2Ptr[17];
					m1Ptr += 3;
				}
				return;
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[1] * m2Ptr[l] + m1Ptr[2] * m2Ptr[2*l];
					m2Ptr++;
				}
				m1Ptr += 3;
			}
			break;
		}
		case 4: {
			if ( l == 6 ) {
				for ( i = 0; i < k; i++ ) {		// Nx4 * 4x6
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[1] * m2Ptr[6] + m1Ptr[2] * m2Ptr[12] + m1Ptr[3] * m2Ptr[18];
					*dstPtr++ = m1Ptr[0] * m2Ptr[1] + m1Ptr[1] * m2Ptr[7] + m1Ptr[2] * m2Ptr[13] + m1Ptr[3] * m2Ptr[19];
					*dstPtr++ = m1Ptr[0] * m2Ptr[2] + m1Ptr[1] * m2Ptr[8] + m1Ptr[2] * m2Ptr[14] + m1Ptr[3] * m2Ptr[20];
					*dstPtr++ = m1Ptr[0] * m2Ptr[3] + m1Ptr[1] * m2Ptr[9] + m1Ptr[2] * m2Ptr[15] + m1Ptr[3] * m2Ptr[21];
					*dstPtr++ = m1Ptr[0] * m2Ptr[4] + m1Ptr[1] * m2Ptr[10] + m1Ptr[2] * m2Ptr[16] + m1Ptr[3] * m2Ptr[22];
					*dstPtr++ = m1Ptr[0] * m2Ptr[5] + m1Ptr[1] * m2Ptr[11] + m1Ptr[2] * m2Ptr[17] + m1Ptr[3] * m2Ptr[23];
					m1Ptr += 4;
				}
				return;
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[1] * m2Ptr[l] + m1Ptr[2] * m2Ptr[2*l] +
									 m1Ptr[3] * m2Ptr[3*l];
					m2Ptr++;
				}
				m1Ptr += 4;
			}
			break;
		}
		case 5: {
			if ( l == 6 ) {
				for ( i = 0; i < k; i++ ) {		// Nx5 * 5x6
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[1] * m2Ptr[6] + m1Ptr[2] * m2Ptr[12] + m1Ptr[3] * m2Ptr[18] + m1Ptr[4] * m2Ptr[24];
					*dstPtr++ = m1Ptr[0] * m2Ptr[1] + m1Ptr[1] * m2Ptr[7] + m1Ptr[2] * m2Ptr[13] + m1Ptr[3] * m2Ptr[19] + m1Ptr[4] * m2Ptr[25];
					*dstPtr++ = m1Ptr[0] * m2Ptr[2] + m1Ptr[1] * m2Ptr[8] + m1Ptr[2] * m2Ptr[14] + m1Ptr[3] * m2Ptr[20] + m1Ptr[4] * m2Ptr[26];
					*dstPtr++ = m1Ptr[0] * m2Ptr[3] + m1Ptr[1] * m2Ptr[9] + m1Ptr[2] * m2Ptr[15] + m1Ptr[3] * m2Ptr[21] + m1Ptr[4] * m2Ptr[27];
					*dstPtr++ = m1Ptr[0] * m2Ptr[4] + m1Ptr[1] * m2Ptr[10] + m1Ptr[2] * m2Ptr[16] + m1Ptr[3] * m2Ptr[22] + m1Ptr[4] * m2Ptr[28];
					*dstPtr++ = m1Ptr[0] * m2Ptr[5] + m1Ptr[1] * m2Ptr[11] + m1Ptr[2] * m2Ptr[17] + m1Ptr[3] * m2Ptr[23] + m1Ptr[4] * m2Ptr[29];
					m1Ptr += 5;
				}
				return;
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[1] * m2Ptr[l] + m1Ptr[2] * m2Ptr[2*l] +
									 m1Ptr[3] * m2Ptr[3*l] + m1Ptr[4] * m2Ptr[4*l];
					m2Ptr++;
				}
				m1Ptr += 5;
			}
			break;
		}
		case 6: {
			switch( k ) {
				case 1: {
					if ( l == 1 ) {		// 1x6 * 6x1
						dstPtr[0] = m1Ptr[0] * m2Ptr[0] + m1Ptr[1] * m2Ptr[1] + m1Ptr[2] * m2Ptr[2] +
									 m1Ptr[3] * m2Ptr[3] + m1Ptr[4] * m2Ptr[4] + m1Ptr[5] * m2Ptr[5];
						return;
					}
					break;
				}
				case 2: {
					if ( l == 2 ) {		// 2x6 * 6x2
						for ( i = 0; i < 2; i++ ) {
							for ( j = 0; j < 2; j++ ) {
								*dstPtr = m1Ptr[0] * m2Ptr[ 0 * 2 + j ]
										+ m1Ptr[1] * m2Ptr[ 1 * 2 + j ]
										+ m1Ptr[2] * m2Ptr[ 2 * 2 + j ]
										+ m1Ptr[3] * m2Ptr[ 3 * 2 + j ]
										+ m1Ptr[4] * m2Ptr[ 4 * 2 + j ]
										+ m1Ptr[5] * m2Ptr[ 5 * 2 + j ];
								dstPtr++;
							}
							m1Ptr += 6;
						}
						return;
					}
					break;
				}
				case 3: {
					if ( l == 3 ) {		// 3x6 * 6x3
						for ( i = 0; i < 3; i++ ) {
							for ( j = 0; j < 3; j++ ) {
								*dstPtr = m1Ptr[0] * m2Ptr[ 0 * 3 + j ]
										+ m1Ptr[1] * m2Ptr[ 1 * 3 + j ]
										+ m1Ptr[2] * m2Ptr[ 2 * 3 + j ]
										+ m1Ptr[3] * m2Ptr[ 3 * 3 + j ]
										+ m1Ptr[4] * m2Ptr[ 4 * 3 + j ]
										+ m1Ptr[5] * m2Ptr[ 5 * 3 + j ];
								dstPtr++;
							}
							m1Ptr += 6;
						}
						return;
					}
					break;
				}
				case 4: {
					if ( l == 4 ) {		// 4x6 * 6x4
						for ( i = 0; i < 4; i++ ) {
							for ( j = 0; j < 4; j++ ) {
								*dstPtr = m1Ptr[0] * m2Ptr[ 0 * 4 + j ]
										+ m1Ptr[1] * m2Ptr[ 1 * 4 + j ]
										+ m1Ptr[2] * m2Ptr[ 2 * 4 + j ]
										+ m1Ptr[3] * m2Ptr[ 3 * 4 + j ]
										+ m1Ptr[4] * m2Ptr[ 4 * 4 + j ]
										+ m1Ptr[5] * m2Ptr[ 5 * 4 + j ];
								dstPtr++;
							}
							m1Ptr += 6;
						}
						return;
					}
				}
				case 5: {
					if ( l == 5 ) {		// 5x6 * 6x5
						for ( i = 0; i < 5; i++ ) {
							for ( j = 0; j < 5; j++ ) {
								*dstPtr = m1Ptr[0] * m2Ptr[ 0 * 5 + j ]
										+ m1Ptr[1] * m2Ptr[ 1 * 5 + j ]
										+ m1Ptr[2] * m2Ptr[ 2 * 5 + j ]
										+ m1Ptr[3] * m2Ptr[ 3 * 5 + j ]
										+ m1Ptr[4] * m2Ptr[ 4 * 5 + j ]
										+ m1Ptr[5] * m2Ptr[ 5 * 5 + j ];
								dstPtr++;
							}
							m1Ptr += 6;
						}
						return;
					}
				}
				case 6: {
					switch( l ) {
						case 1: {		// 6x6 * 6x1
							for ( i = 0; i < 6; i++ ) {
								*dstPtr = m1Ptr[0] * m2Ptr[ 0 * 1 ]
										+ m1Ptr[1] * m2Ptr[ 1 * 1 ]
										+ m1Ptr[2] * m2Ptr[ 2 * 1 ]
										+ m1Ptr[3] * m2Ptr[ 3 * 1 ]
										+ m1Ptr[4] * m2Ptr[ 4 * 1 ]
										+ m1Ptr[5] * m2Ptr[ 5 * 1 ];
								dstPtr++;
								m1Ptr += 6;
							}
							return;
						}
						case 2: {		// 6x6 * 6x2
							for ( i = 0; i < 6; i++ ) {
								for ( j = 0; j < 2; j++ ) {
									*dstPtr = m1Ptr[0] * m2Ptr[ 0 * 2 + j ]
											+ m1Ptr[1] * m2Ptr[ 1 * 2 + j ]
											+ m1Ptr[2] * m2Ptr[ 2 * 2 + j ]
											+ m1Ptr[3] * m2Ptr[ 3 * 2 + j ]
											+ m1Ptr[4] * m2Ptr[ 4 * 2 + j ]
											+ m1Ptr[5] * m2Ptr[ 5 * 2 + j ];
									dstPtr++;
								}
								m1Ptr += 6;
							}
							return;
						}
						case 3: {		// 6x6 * 6x3
							for ( i = 0; i < 6; i++ ) {
								for ( j = 0; j < 3; j++ ) {
									*dstPtr = m1Ptr[0] * m2Ptr[ 0 * 3 + j ]
											+ m1Ptr[1] * m2Ptr[ 1 * 3 + j ]
											+ m1Ptr[2] * m2Ptr[ 2 * 3 + j ]
											+ m1Ptr[3] * m2Ptr[ 3 * 3 + j ]
											+ m1Ptr[4] * m2Ptr[ 4 * 3 + j ]
											+ m1Ptr[5] * m2Ptr[ 5 * 3 + j ];
									dstPtr++;
								}
								m1Ptr += 6;
							}
							return;
						}
						case 4: {		// 6x6 * 6x4
							for ( i = 0; i < 6; i++ ) {
								for ( j = 0; j < 4; j++ ) {
									*dstPtr = m1Ptr[0] * m2Ptr[ 0 * 4 + j ]
											+ m1Ptr[1] * m2Ptr[ 1 * 4 + j ]
											+ m1Ptr[2] * m2Ptr[ 2 * 4 + j ]
											+ m1Ptr[3] * m2Ptr[ 3 * 4 + j ]
											+ m1Ptr[4] * m2Ptr[ 4 * 4 + j ]
											+ m1Ptr[5] * m2Ptr[ 5 * 4 + j ];
									dstPtr++;
								}
								m1Ptr += 6;
							}
							return;
						}
						case 5: {		// 6x6 * 6x5
							for ( i = 0; i < 6; i++ ) {
								for ( j = 0; j < 5; j++ ) {
									*dstPtr = m1Ptr[0] * m2Ptr[ 0 * 5 + j ]
											+ m1Ptr[1] * m2Ptr[ 1 * 5 + j ]
											+ m1Ptr[2] * m2Ptr[ 2 * 5 + j ]
											+ m1Ptr[3] * m2Ptr[ 3 * 5 + j ]
											+ m1Ptr[4] * m2Ptr[ 4 * 5 + j ]
											+ m1Ptr[5] * m2Ptr[ 5 * 5 + j ];
									dstPtr++;
								}
								m1Ptr += 6;
							}
							return;
						}
						case 6: {		// 6x6 * 6x6
							for ( i = 0; i < 6; i++ ) {
								for ( j = 0; j < 6; j++ ) {
									*dstPtr = m1Ptr[0] * m2Ptr[ 0 * 6 + j ]
											+ m1Ptr[1] * m2Ptr[ 1 * 6 + j ]
											+ m1Ptr[2] * m2Ptr[ 2 * 6 + j ]
											+ m1Ptr[3] * m2Ptr[ 3 * 6 + j ]
											+ m1Ptr[4] * m2Ptr[ 4 * 6 + j ]
											+ m1Ptr[5] * m2Ptr[ 5 * 6 + j ];
									dstPtr++;
								}
								m1Ptr += 6;
							}
							return;
						}
					}
				}
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[1] * m2Ptr[l] + m1Ptr[2] * m2Ptr[2*l] +
									 m1Ptr[3] * m2Ptr[3*l] + m1Ptr[4] * m2Ptr[4*l] + m1Ptr[5] * m2Ptr[5*l];
					m2Ptr++;
				}
				m1Ptr += 6;
			}
			break;
		}
		default: {
			// Reduction-free, unit-stride: tile output columns j by vl, accumulate m1[i][n] * m2[n][j..j+vl].
			const int nc = m1.GetNumColumns();
			const float *m2Base = m2.ToFloatPtr();
			if ( nc > 0 ) {
				const size_t vlmax = __riscv_vsetvlmax_e32m8();
				for ( i = 0; i < k; i++ ) {
					float *dRow = dstPtr + (ptrdiff_t)i * l;
					const float *m1Row = m1Ptr + (ptrdiff_t)i * nc;
					int j0 = 0;
					for ( ; l - j0 >= (int)vlmax; j0 += (int)vlmax ) {
						vfloat32m8_t acc = __riscv_vfmul_vf_f32m8( __riscv_vle32_v_f32m8( m2Base + j0, vlmax ), m1Row[0], vlmax );
						for ( int n = 1; n < nc; n++ ) {
							vfloat32m8_t m2v = __riscv_vle32_v_f32m8( m2Base + (ptrdiff_t)n * l + j0, vlmax );
							acc = __riscv_vfmacc_vf_f32m8( acc, m1Row[n], m2v, vlmax );
						}
						__riscv_vse32_v_f32m8( dRow + j0, acc, vlmax );
					}
					if ( j0 < l ) {
						size_t vl = __riscv_vsetvl_e32m8( l - j0 );
						vfloat32m8_t acc = __riscv_vfmul_vf_f32m8( __riscv_vle32_v_f32m8( m2Base + j0, vl ), m1Row[0], vl );
						for ( int n = 1; n < nc; n++ ) {
							vfloat32m8_t m2v = __riscv_vle32_v_f32m8( m2Base + (ptrdiff_t)n * l + j0, vl );
							acc = __riscv_vfmacc_vf_f32m8( acc, m1Row[n], m2v, vl );
						}
						__riscv_vse32_v_f32m8( dRow + j0, acc, vl );
					}
				}
			}
			break;
		}
	}
}

void VPCALL idSIMD_RVV::MatX_TransposeMultiplyMatX( idMatX &dst, const idMatX &m1, const idMatX &m2 ) {
	int i, j, k, l;
	float *dstPtr;
	const float *m1Ptr, *m2Ptr;

	assert( m1.GetNumRows() == m2.GetNumRows() );

	m1Ptr = m1.ToFloatPtr();
	m2Ptr = m2.ToFloatPtr();
	dstPtr = dst.ToFloatPtr();
	k = m1.GetNumColumns();
	l = m2.GetNumColumns();

	switch( m1.GetNumRows() ) {
		case 1:
			if ( k == 6 && l == 1 ) {			// 1x6 * 1x1
				for ( i = 0; i < 6; i++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0];
					m1Ptr++;
				}
				return;
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0];
					m2Ptr++;
				}
				m1Ptr++;
			}
			break;
		case 2:
			if ( k == 6 && l == 2 ) {			// 2x6 * 2x2
				for ( i = 0; i < 6; i++ ) {
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*2+0] + m1Ptr[1*6] * m2Ptr[1*2+0];
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*2+1] + m1Ptr[1*6] * m2Ptr[1*2+1];
					m1Ptr++;
				}
				return;
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[k] * m2Ptr[l];
					m2Ptr++;
				}
				m1Ptr++;
			}
			break;
		case 3:
			if ( k == 6 && l == 3 ) {			// 3x6 * 3x3
				for ( i = 0; i < 6; i++ ) {
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*3+0] + m1Ptr[1*6] * m2Ptr[1*3+0] + m1Ptr[2*6] * m2Ptr[2*3+0];
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*3+1] + m1Ptr[1*6] * m2Ptr[1*3+1] + m1Ptr[2*6] * m2Ptr[2*3+1];
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*3+2] + m1Ptr[1*6] * m2Ptr[1*3+2] + m1Ptr[2*6] * m2Ptr[2*3+2];
					m1Ptr++;
				}
				return;
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[k] * m2Ptr[l] + m1Ptr[2*k] * m2Ptr[2*l];
					m2Ptr++;
				}
				m1Ptr++;
			}
			break;
		case 4:
			if ( k == 6 && l == 4 ) {			// 4x6 * 4x4
				for ( i = 0; i < 6; i++ ) {
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*4+0] + m1Ptr[1*6] * m2Ptr[1*4+0] + m1Ptr[2*6] * m2Ptr[2*4+0] + m1Ptr[3*6] * m2Ptr[3*4+0];
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*4+1] + m1Ptr[1*6] * m2Ptr[1*4+1] + m1Ptr[2*6] * m2Ptr[2*4+1] + m1Ptr[3*6] * m2Ptr[3*4+1];
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*4+2] + m1Ptr[1*6] * m2Ptr[1*4+2] + m1Ptr[2*6] * m2Ptr[2*4+2] + m1Ptr[3*6] * m2Ptr[3*4+2];
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*4+3] + m1Ptr[1*6] * m2Ptr[1*4+3] + m1Ptr[2*6] * m2Ptr[2*4+3] + m1Ptr[3*6] * m2Ptr[3*4+3];
					m1Ptr++;
				}
				return;
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[k] * m2Ptr[l] + m1Ptr[2*k] * m2Ptr[2*l] +
									m1Ptr[3*k] * m2Ptr[3*l];
					m2Ptr++;
				}
				m1Ptr++;
			}
			break;
		case 5:
			if ( k == 6 && l == 5 ) {			// 5x6 * 5x5
				for ( i = 0; i < 6; i++ ) {
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*5+0] + m1Ptr[1*6] * m2Ptr[1*5+0] + m1Ptr[2*6] * m2Ptr[2*5+0] + m1Ptr[3*6] * m2Ptr[3*5+0] + m1Ptr[4*6] * m2Ptr[4*5+0];
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*5+1] + m1Ptr[1*6] * m2Ptr[1*5+1] + m1Ptr[2*6] * m2Ptr[2*5+1] + m1Ptr[3*6] * m2Ptr[3*5+1] + m1Ptr[4*6] * m2Ptr[4*5+1];
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*5+2] + m1Ptr[1*6] * m2Ptr[1*5+2] + m1Ptr[2*6] * m2Ptr[2*5+2] + m1Ptr[3*6] * m2Ptr[3*5+2] + m1Ptr[4*6] * m2Ptr[4*5+2];
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*5+3] + m1Ptr[1*6] * m2Ptr[1*5+3] + m1Ptr[2*6] * m2Ptr[2*5+3] + m1Ptr[3*6] * m2Ptr[3*5+3] + m1Ptr[4*6] * m2Ptr[4*5+3];
					*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*5+4] + m1Ptr[1*6] * m2Ptr[1*5+4] + m1Ptr[2*6] * m2Ptr[2*5+4] + m1Ptr[3*6] * m2Ptr[3*5+4] + m1Ptr[4*6] * m2Ptr[4*5+4];
					m1Ptr++;
				}
				return;
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[k] * m2Ptr[l] + m1Ptr[2*k] * m2Ptr[2*l] +
									m1Ptr[3*k] * m2Ptr[3*l] + m1Ptr[4*k] * m2Ptr[4*l];
					m2Ptr++;
				}
				m1Ptr++;
			}
			break;
		case 6:
			if ( l == 6 ) {
				switch( k ) {
					case 1:						// 6x1 * 6x6
						m2Ptr = m2.ToFloatPtr();
						for ( j = 0; j < 6; j++ ) {
							*dstPtr++ = m1Ptr[0*1] * m2Ptr[0*6] +
										m1Ptr[1*1] * m2Ptr[1*6] +
										m1Ptr[2*1] * m2Ptr[2*6] +
										m1Ptr[3*1] * m2Ptr[3*6] +
										m1Ptr[4*1] * m2Ptr[4*6] +
										m1Ptr[5*1] * m2Ptr[5*6];
							m2Ptr++;
						}
						return;
					case 2:						// 6x2 * 6x6
						for ( i = 0; i < 2; i++ ) {
							m2Ptr = m2.ToFloatPtr();
							for ( j = 0; j < 6; j++ ) {
								*dstPtr++ = m1Ptr[0*2] * m2Ptr[0*6] +
											m1Ptr[1*2] * m2Ptr[1*6] +
											m1Ptr[2*2] * m2Ptr[2*6] +
											m1Ptr[3*2] * m2Ptr[3*6] +
											m1Ptr[4*2] * m2Ptr[4*6] +
											m1Ptr[5*2] * m2Ptr[5*6];
								m2Ptr++;
							}
							m1Ptr++;
						}
						return;
					case 3:						// 6x3 * 6x6
						for ( i = 0; i < 3; i++ ) {
							m2Ptr = m2.ToFloatPtr();
							for ( j = 0; j < 6; j++ ) {
								*dstPtr++ = m1Ptr[0*3] * m2Ptr[0*6] +
											m1Ptr[1*3] * m2Ptr[1*6] +
											m1Ptr[2*3] * m2Ptr[2*6] +
											m1Ptr[3*3] * m2Ptr[3*6] +
											m1Ptr[4*3] * m2Ptr[4*6] +
											m1Ptr[5*3] * m2Ptr[5*6];
								m2Ptr++;
							}
							m1Ptr++;
						}
						return;
					case 4:						// 6x4 * 6x6
						for ( i = 0; i < 4; i++ ) {
							m2Ptr = m2.ToFloatPtr();
							for ( j = 0; j < 6; j++ ) {
								*dstPtr++ = m1Ptr[0*4] * m2Ptr[0*6] +
											m1Ptr[1*4] * m2Ptr[1*6] +
											m1Ptr[2*4] * m2Ptr[2*6] +
											m1Ptr[3*4] * m2Ptr[3*6] +
											m1Ptr[4*4] * m2Ptr[4*6] +
											m1Ptr[5*4] * m2Ptr[5*6];
								m2Ptr++;
							}
							m1Ptr++;
						}
						return;
					case 5:						// 6x5 * 6x6
						for ( i = 0; i < 5; i++ ) {
							m2Ptr = m2.ToFloatPtr();
							for ( j = 0; j < 6; j++ ) {
								*dstPtr++ = m1Ptr[0*5] * m2Ptr[0*6] +
											m1Ptr[1*5] * m2Ptr[1*6] +
											m1Ptr[2*5] * m2Ptr[2*6] +
											m1Ptr[3*5] * m2Ptr[3*6] +
											m1Ptr[4*5] * m2Ptr[4*6] +
											m1Ptr[5*5] * m2Ptr[5*6];
								m2Ptr++;
							}
							m1Ptr++;
						}
						return;
					case 6:						// 6x6 * 6x6
						for ( i = 0; i < 6; i++ ) {
							m2Ptr = m2.ToFloatPtr();
							for ( j = 0; j < 6; j++ ) {
								*dstPtr++ = m1Ptr[0*6] * m2Ptr[0*6] +
											m1Ptr[1*6] * m2Ptr[1*6] +
											m1Ptr[2*6] * m2Ptr[2*6] +
											m1Ptr[3*6] * m2Ptr[3*6] +
											m1Ptr[4*6] * m2Ptr[4*6] +
											m1Ptr[5*6] * m2Ptr[5*6];
								m2Ptr++;
							}
							m1Ptr++;
						}
						return;
				}
			}
			for ( i = 0; i < k; i++ ) {
				m2Ptr = m2.ToFloatPtr();
				for ( j = 0; j < l; j++ ) {
					*dstPtr++ = m1Ptr[0] * m2Ptr[0] + m1Ptr[k] * m2Ptr[l] + m1Ptr[2*k] * m2Ptr[2*l] +
									m1Ptr[3*k] * m2Ptr[3*l] + m1Ptr[4*k] * m2Ptr[4*l] + m1Ptr[5*k] * m2Ptr[5*l];
					m2Ptr++;
				}
				m1Ptr++;
			}
			break;
		default: {
			// Reduction-free, unit-stride: dst[i][j] = sum_n m1[n][i] * m2[n][j].
			const int nr = m1.GetNumRows();
			const float *m1Base = m1.ToFloatPtr();
			const float *m2Base = m2.ToFloatPtr();
			if ( nr > 0 ) {
				const size_t vlmax = __riscv_vsetvlmax_e32m8();
				for ( i = 0; i < k; i++ ) {
					float *dRow = dstPtr + (ptrdiff_t)i * l;
					int j0 = 0;
					for ( ; l - j0 >= (int)vlmax; j0 += (int)vlmax ) {
						vfloat32m8_t acc = __riscv_vfmul_vf_f32m8( __riscv_vle32_v_f32m8( m2Base + j0, vlmax ), m1Base[i], vlmax );
						for ( int n = 1; n < nr; n++ ) {
							vfloat32m8_t m2v = __riscv_vle32_v_f32m8( m2Base + (ptrdiff_t)n * l + j0, vlmax );
							acc = __riscv_vfmacc_vf_f32m8( acc, m1Base[(ptrdiff_t)n * k + i], m2v, vlmax );
						}
						__riscv_vse32_v_f32m8( dRow + j0, acc, vlmax );
					}
					if ( j0 < l ) {
						size_t vl = __riscv_vsetvl_e32m8( l - j0 );
						vfloat32m8_t acc = __riscv_vfmul_vf_f32m8( __riscv_vle32_v_f32m8( m2Base + j0, vl ), m1Base[i], vl );
						for ( int n = 1; n < nr; n++ ) {
							vfloat32m8_t m2v = __riscv_vle32_v_f32m8( m2Base + (ptrdiff_t)n * l + j0, vl );
							acc = __riscv_vfmacc_vf_f32m8( acc, m1Base[(ptrdiff_t)n * k + i], m2v, vl );
						}
						__riscv_vse32_v_f32m8( dRow + j0, acc, vl );
					}
				}
			}
			break;
		}
	}
}

void VPCALL idSIMD_RVV::MatX_LowerTriangularSolve( const idMatX &L, float *x, const float *b, const int n, int skip ) {
	if ( skip >= n ) {
		return;
	}
	if ( n < 64 ) {
		idSIMD_Generic::MatX_LowerTriangularSolve( L, x, b, n, skip );
		return;
	}
	const int scalarEnd = 64;
	if ( skip < scalarEnd ) {
		idSIMD_Generic::MatX_LowerTriangularSolve( L, x, b, scalarEnd, skip );
		skip = scalarEnd;
	}
	const int nc = L.GetNumColumns();
	const float *lptr = L[skip];
	for ( int i = skip; i < n; i++ ) {
		x[i] = b[i] - RVV_DotF32( lptr, x, i );
		lptr += nc;
	}
}

void VPCALL idSIMD_RVV::MatX_LowerTriangularSolveTranspose( const idMatX &L, float *x, const float *b, const int n ) {
	if ( n < 8 ) {
		idSIMD_Generic::MatX_LowerTriangularSolveTranspose( L, x, b, n );
		return;
	}
	const float *lptr = L.ToFloatPtr();
	const int nc = L.GetNumColumns();
	if ( x != b ) {
		Memcpy( x, b, n * (int)sizeof( float ) );
	}
	const size_t vlmax1 = __riscv_vsetvlmax_e32m1();
	// Right-looking SAXPY back-substitution: row j of L is unit-stride contiguous.
	// Use vfmacc.vf with (-xj) so Patched QEMU hits the inline AVX2 FMA fast path.
	for ( int j = n - 1; j >= 1; j-- ) {
		const float neg_xj = -x[j];
		if ( neg_xj == 0.0f ) {
			continue;
		}
		const float *row = lptr + (ptrdiff_t)j * nc;
		int k = 0;
		for ( ; j - k >= (int)vlmax1; k += (int)vlmax1 ) {
			vfloat32m1_t vx = __riscv_vle32_v_f32m1( x + k, vlmax1 );
			vfloat32m1_t vr = __riscv_vle32_v_f32m1( row + k, vlmax1 );
			__riscv_vse32_v_f32m1( x + k, __riscv_vfmacc_vf_f32m1( vx, neg_xj, vr, vlmax1 ), vlmax1 );
		}
		for ( ; k < j; k++ ) {
			x[k] += neg_xj * row[k];
		}
	}
}

bool VPCALL idSIMD_RVV::MatX_LDLTFactor( idMatX &mat, idVecX &invDiag, const int n ) {
	if ( n < 12 ) {
		return idSIMD_Generic::MatX_LDLTFactor( mat, invDiag, n );
	}
	// Right-looking LDL^T factorization: zero horizontal reductions (vfredusum),
	// 100% unit-stride contiguous SAXPY trailing updates in the O(n^3) inner loop.
	float *v = (float *)_alloca16( n * sizeof( float ) );
	const int nc = mat.GetNumColumns();
	float *base = mat.ToFloatPtr();
	const size_t vlmax1 = __riscv_vsetvlmax_e32m1();

	for ( int i = 0; i < n; i++ ) {
		const float diag = base[(ptrdiff_t)i * nc + i];
		if ( diag == 0.0f ) {
			return false;
		}
		const float invD = 1.0f / diag;
		invDiag[i] = invD;
		if ( i + 1 >= n ) {
			return true;
		}
		// Extract column i below diagonal into contiguous v[i+1..n-1] and scale L[j][i].
		float *rowPtr = base + (ptrdiff_t)( i + 1 ) * nc;
		for ( int j = i + 1; j < n; j++ ) {
			const float aji = rowPtr[i];
			v[j] = aji;
			rowPtr[i] = aji * invD;
			rowPtr += nc;
		}
		// Rank-1 update of lower triangle: for j = i+1..n-1, row j cols [i+1..j] -= L[j][i] * v[i+1..j].
		rowPtr = base + (ptrdiff_t)( i + 1 ) * nc;
		for ( int j = i + 1; j < n; j++ ) {
			const float negL = -rowPtr[i];
			if ( negL != 0.0f ) {
				int k = i + 1;
				const int end = j + 1;
				for ( ; end - k >= (int)vlmax1; k += (int)vlmax1 ) {
					vfloat32m1_t va = __riscv_vle32_v_f32m1( rowPtr + k, vlmax1 );
					vfloat32m1_t vv = __riscv_vle32_v_f32m1( v + k, vlmax1 );
					__riscv_vse32_v_f32m1( rowPtr + k, __riscv_vfmacc_vf_f32m1( va, negL, vv, vlmax1 ), vlmax1 );
				}
				for ( ; k < end; k++ ) {
					rowPtr[k] += negL * v[k];
				}
			}
			rowPtr += nc;
		}
	}
	return true;
}

#else

void VPCALL idSIMD_RVV::Add( float *dst, const float constant, const float *src, const int count ) { idSIMD_Generic::Add( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::Add( float *dst, const float *src0, const float *src1, const int count ) { idSIMD_Generic::Add( dst, src0, src1, count ); }
void VPCALL idSIMD_RVV::Sub( float *dst, const float constant, const float *src, const int count ) { idSIMD_Generic::Sub( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::Sub( float *dst, const float *src0, const float *src1, const int count ) { idSIMD_Generic::Sub( dst, src0, src1, count ); }
void VPCALL idSIMD_RVV::Mul( float *dst, const float constant, const float *src, const int count ) { idSIMD_Generic::Mul( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::Mul( float *dst, const float *src0, const float *src1, const int count ) { idSIMD_Generic::Mul( dst, src0, src1, count ); }
void VPCALL idSIMD_RVV::Div( float *dst, const float constant, const float *src, const int count ) { idSIMD_Generic::Div( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::Div( float *dst, const float *src0, const float *src1, const int count ) { idSIMD_Generic::Div( dst, src0, src1, count ); }
void VPCALL idSIMD_RVV::MulAdd( float *dst, const float constant, const float *src, const int count ) { idSIMD_Generic::MulAdd( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::MulAdd( float *dst, const float *src0, const float *src1, const int count ) { idSIMD_Generic::MulAdd( dst, src0, src1, count ); }
void VPCALL idSIMD_RVV::MulSub( float *dst, const float constant, const float *src, const int count ) { idSIMD_Generic::MulSub( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::MulSub( float *dst, const float *src0, const float *src1, const int count ) { idSIMD_Generic::MulSub( dst, src0, src1, count ); }
void VPCALL idSIMD_RVV::Dot( float *dst, const idVec3 &constant, const idVec3 *src, const int count ) { idSIMD_Generic::Dot( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::Dot( float *dst, const idVec3 &constant, const idPlane *src, const int count ) { idSIMD_Generic::Dot( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::Dot( float *dst, const idVec3 &constant, const idDrawVert *src, const int count ) { idSIMD_Generic::Dot( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::Dot( float *dst, const idPlane &constant, const idVec3 *src, const int count ) { idSIMD_Generic::Dot( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::Dot( float *dst, const idPlane &constant, const idPlane *src, const int count ) { idSIMD_Generic::Dot( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::Dot( float *dst, const idPlane &constant, const idDrawVert *src, const int count ) { idSIMD_Generic::Dot( dst, constant, src, count ); }
void VPCALL idSIMD_RVV::Dot( float *dst, const idVec3 *src0, const idVec3 *src1, const int count ) { idSIMD_Generic::Dot( dst, src0, src1, count ); }
void VPCALL idSIMD_RVV::Dot( float &dot, const float *src1, const float *src2, const int count ) { idSIMD_Generic::Dot( dot, src1, src2, count ); }
void VPCALL idSIMD_RVV::MinMax( float &min, float &max, const float *src, const int count ) { idSIMD_Generic::MinMax( min, max, src, count ); }
void VPCALL idSIMD_RVV::MinMax( idVec2 &min, idVec2 &max, const idVec2 *src, const int count ) { idSIMD_Generic::MinMax( min, max, src, count ); }
void VPCALL idSIMD_RVV::MinMax( idVec3 &min, idVec3 &max, const idVec3 *src, const int count ) { idSIMD_Generic::MinMax( min, max, src, count ); }
void VPCALL idSIMD_RVV::MinMax( idVec3 &min, idVec3 &max, const idDrawVert *src, const int count ) { idSIMD_Generic::MinMax( min, max, src, count ); }
void VPCALL idSIMD_RVV::MinMax( idVec3 &min, idVec3 &max, const idDrawVert *src, const int *indexes, const int count ) { idSIMD_Generic::MinMax( min, max, src, indexes, count ); }
void VPCALL idSIMD_RVV::CmpGT( byte *dst, const float *src0, const float constant, const int count ) { idSIMD_Generic::CmpGT( dst, src0, constant, count ); }
void VPCALL idSIMD_RVV::CmpGT( byte *dst, const byte bitNum, const float *src0, const float constant, const int count ) { idSIMD_Generic::CmpGT( dst, bitNum, src0, constant, count ); }
void VPCALL idSIMD_RVV::CmpGE( byte *dst, const float *src0, const float constant, const int count ) { idSIMD_Generic::CmpGE( dst, src0, constant, count ); }
void VPCALL idSIMD_RVV::CmpGE( byte *dst, const byte bitNum, const float *src0, const float constant, const int count ) { idSIMD_Generic::CmpGE( dst, bitNum, src0, constant, count ); }
void VPCALL idSIMD_RVV::CmpLT( byte *dst, const float *src0, const float constant, const int count ) { idSIMD_Generic::CmpLT( dst, src0, constant, count ); }
void VPCALL idSIMD_RVV::CmpLT( byte *dst, const byte bitNum, const float *src0, const float constant, const int count ) { idSIMD_Generic::CmpLT( dst, bitNum, src0, constant, count ); }
void VPCALL idSIMD_RVV::CmpLE( byte *dst, const float *src0, const float constant, const int count ) { idSIMD_Generic::CmpLE( dst, src0, constant, count ); }
void VPCALL idSIMD_RVV::CmpLE( byte *dst, const byte bitNum, const float *src0, const float constant, const int count ) { idSIMD_Generic::CmpLE( dst, bitNum, src0, constant, count ); }
void VPCALL idSIMD_RVV::Clamp( float *dst, const float *src, const float min, const float max, const int count ) { idSIMD_Generic::Clamp( dst, src, min, max, count ); }
void VPCALL idSIMD_RVV::ClampMin( float *dst, const float *src, const float min, const int count ) { idSIMD_Generic::ClampMin( dst, src, min, count ); }
void VPCALL idSIMD_RVV::ClampMax( float *dst, const float *src, const float max, const int count ) { idSIMD_Generic::ClampMax( dst, src, max, count ); }
void VPCALL idSIMD_RVV::Memcpy( void *dst, const void *src, const int count ) { idSIMD_Generic::Memcpy( dst, src, count ); }
void VPCALL idSIMD_RVV::Memset( void *dst, const int val, const int count ) { idSIMD_Generic::Memset( dst, val, count ); }
void VPCALL idSIMD_RVV::Zero16( float *dst, const int count ) { idSIMD_Generic::Zero16( dst, count ); }
void VPCALL idSIMD_RVV::Negate16( float *dst, const int count ) { idSIMD_Generic::Negate16( dst, count ); }
void VPCALL idSIMD_RVV::Copy16( float *dst, const float *src, const int count ) { idSIMD_Generic::Copy16( dst, src, count ); }
void VPCALL idSIMD_RVV::Add16( float *dst, const float *src1, const float *src2, const int count ) { idSIMD_Generic::Add16( dst, src1, src2, count ); }
void VPCALL idSIMD_RVV::Sub16( float *dst, const float *src1, const float *src2, const int count ) { idSIMD_Generic::Sub16( dst, src1, src2, count ); }
void VPCALL idSIMD_RVV::Mul16( float *dst, const float *src1, const float constant, const int count ) { idSIMD_Generic::Mul16( dst, src1, constant, count ); }
void VPCALL idSIMD_RVV::AddAssign16( float *dst, const float *src, const int count ) { idSIMD_Generic::AddAssign16( dst, src, count ); }
void VPCALL idSIMD_RVV::SubAssign16( float *dst, const float *src, const int count ) { idSIMD_Generic::SubAssign16( dst, src, count ); }
void VPCALL idSIMD_RVV::MulAssign16( float *dst, const float constant, const int count ) { idSIMD_Generic::MulAssign16( dst, constant, count ); }
int VPCALL idSIMD_RVV::CreateVertexProgramShadowCache( idVec4 *vertexCache, const idDrawVert *verts, const int numVerts ) { return idSIMD_Generic::CreateVertexProgramShadowCache( vertexCache, verts, numVerts ); }
void VPCALL idSIMD_RVV::MixSoundTwoSpeakerMono( float *mixBuffer, const float *samples, const int numSamples, const float lastV[2], const float currentV[2] ) { idSIMD_Generic::MixSoundTwoSpeakerMono( mixBuffer, samples, numSamples, lastV, currentV ); }
void VPCALL idSIMD_RVV::MixSoundTwoSpeakerStereo( float *mixBuffer, const float *samples, const int numSamples, const float lastV[2], const float currentV[2] ) { idSIMD_Generic::MixSoundTwoSpeakerStereo( mixBuffer, samples, numSamples, lastV, currentV ); }
void VPCALL idSIMD_RVV::MixedSoundToSamples( short *samples, const float *mixBuffer, const int numSamples ) { idSIMD_Generic::MixedSoundToSamples( samples, mixBuffer, numSamples ); }


void VPCALL idSIMD_RVV::BlendJoints( idJointQuat *joints, const idJointQuat *blendJoints, const float lerp, const int *index, const int numJoints ) { idSIMD_Generic::BlendJoints( joints, blendJoints, lerp, index, numJoints ); }
void VPCALL idSIMD_RVV::ConvertJointQuatsToJointMats( idJointMat *jointMats, const idJointQuat *jointQuats, const int numJoints ) { idSIMD_Generic::ConvertJointQuatsToJointMats( jointMats, jointQuats, numJoints ); }
void VPCALL idSIMD_RVV::ConvertJointMatsToJointQuats( idJointQuat *jointQuats, const idJointMat *jointMats, const int numJoints ) { idSIMD_Generic::ConvertJointMatsToJointQuats( jointQuats, jointMats, numJoints ); }
void VPCALL idSIMD_RVV::TransformJoints( idJointMat *jointMats, const int *parents, const int firstJoint, const int lastJoint ) { idSIMD_Generic::TransformJoints( jointMats, parents, firstJoint, lastJoint ); }
void VPCALL idSIMD_RVV::UntransformJoints( idJointMat *jointMats, const int *parents, const int firstJoint, const int lastJoint ) { idSIMD_Generic::UntransformJoints( jointMats, parents, firstJoint, lastJoint ); }
void VPCALL idSIMD_RVV::TransformVerts( idDrawVert *verts, const int numVerts, const idJointMat *joints, const idVec4 *weights, const int *index, const int numWeights ) { idSIMD_Generic::TransformVerts( verts, numVerts, joints, weights, index, numWeights ); }
void VPCALL idSIMD_RVV::TracePointCull( byte *cullBits, byte &totalOr, const float radius, const idPlane *planes, const idDrawVert *verts, const int numVerts ) { idSIMD_Generic::TracePointCull( cullBits, totalOr, radius, planes, verts, numVerts ); }
void VPCALL idSIMD_RVV::DecalPointCull( byte *cullBits, const idPlane *planes, const idDrawVert *verts, const int numVerts ) { idSIMD_Generic::DecalPointCull( cullBits, planes, verts, numVerts ); }
void VPCALL idSIMD_RVV::OverlayPointCull( byte *cullBits, idVec2 *texCoords, const idPlane *planes, const idDrawVert *verts, const int numVerts ) { idSIMD_Generic::OverlayPointCull( cullBits, texCoords, planes, verts, numVerts ); }
void VPCALL idSIMD_RVV::DeriveTriPlanes( idPlane *planes, const idDrawVert *verts, const int numVerts, const int *indexes, const int numIndexes ) { idSIMD_Generic::DeriveTriPlanes( planes, verts, numVerts, indexes, numIndexes ); }
void VPCALL idSIMD_RVV::DeriveTangents( idPlane *planes, idDrawVert *verts, const int numVerts, const int *indexes, const int numIndexes ) { idSIMD_Generic::DeriveTangents( planes, verts, numVerts, indexes, numIndexes ); }
void VPCALL idSIMD_RVV::DeriveUnsmoothedTangents( idDrawVert *verts, const dominantTri_s *dominantTris, const int numVerts ) { idSIMD_Generic::DeriveUnsmoothedTangents( verts, dominantTris, numVerts ); }
void VPCALL idSIMD_RVV::NormalizeTangents( idDrawVert *verts, const int numVerts ) { idSIMD_Generic::NormalizeTangents( verts, numVerts ); }
void VPCALL idSIMD_RVV::CreateTextureSpaceLightVectors( idVec3 *lightVectors, const idVec3 &lightOrigin, const idDrawVert *verts, const int numVerts, const int *indexes, const int numIndexes ) { idSIMD_Generic::CreateTextureSpaceLightVectors( lightVectors, lightOrigin, verts, numVerts, indexes, numIndexes ); }
void VPCALL idSIMD_RVV::CreateSpecularTextureCoords( idVec4 *texCoords, const idVec3 &lightOrigin, const idVec3 &viewOrigin, const idDrawVert *verts, const int numVerts, const int *indexes, const int numIndexes ) { idSIMD_Generic::CreateSpecularTextureCoords( texCoords, lightOrigin, viewOrigin, verts, numVerts, indexes, numIndexes ); }
int VPCALL idSIMD_RVV::CreateShadowCache( idVec4 *vertexCache, int *vertRemap, const idVec3 &lightOrigin, const idDrawVert *verts, const int numVerts ) { return idSIMD_Generic::CreateShadowCache( vertexCache, vertRemap, lightOrigin, verts, numVerts ); }
void VPCALL idSIMD_RVV::UpSamplePCMTo44kHz( float *dest, const short *src, const int numSamples, const int kHz, const int numChannels ) { idSIMD_Generic::UpSamplePCMTo44kHz( dest, src, numSamples, kHz, numChannels ); }
void VPCALL idSIMD_RVV::UpSampleOGGTo44kHz( float *dest, const float * const *ogg, const int numSamples, const int kHz, const int numChannels ) { idSIMD_Generic::UpSampleOGGTo44kHz( dest, ogg, numSamples, kHz, numChannels ); }
void VPCALL idSIMD_RVV::MixSoundSixSpeakerMono( float *mixBuffer, const float *samples, const int numSamples, const float lastV[6], const float currentV[6] ) { idSIMD_Generic::MixSoundSixSpeakerMono( mixBuffer, samples, numSamples, lastV, currentV ); }
void VPCALL idSIMD_RVV::MixSoundSixSpeakerStereo( float *mixBuffer, const float *samples, const int numSamples, const float lastV[6], const float currentV[6] ) { idSIMD_Generic::MixSoundSixSpeakerStereo( mixBuffer, samples, numSamples, lastV, currentV ); }
void VPCALL idSIMD_RVV::MatX_MultiplyVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) { idSIMD_Generic::MatX_MultiplyVecX( dst, mat, vec ); }
void VPCALL idSIMD_RVV::MatX_MultiplyAddVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) { idSIMD_Generic::MatX_MultiplyAddVecX( dst, mat, vec ); }
void VPCALL idSIMD_RVV::MatX_MultiplySubVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) { idSIMD_Generic::MatX_MultiplySubVecX( dst, mat, vec ); }
void VPCALL idSIMD_RVV::MatX_TransposeMultiplyVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) { idSIMD_Generic::MatX_TransposeMultiplyVecX( dst, mat, vec ); }
void VPCALL idSIMD_RVV::MatX_TransposeMultiplyAddVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) { idSIMD_Generic::MatX_TransposeMultiplyAddVecX( dst, mat, vec ); }
void VPCALL idSIMD_RVV::MatX_TransposeMultiplySubVecX( idVecX &dst, const idMatX &mat, const idVecX &vec ) { idSIMD_Generic::MatX_TransposeMultiplySubVecX( dst, mat, vec ); }
void VPCALL idSIMD_RVV::MatX_MultiplyMatX( idMatX &dst, const idMatX &m1, const idMatX &m2 ) { idSIMD_Generic::MatX_MultiplyMatX( dst, m1, m2 ); }
void VPCALL idSIMD_RVV::MatX_TransposeMultiplyMatX( idMatX &dst, const idMatX &m1, const idMatX &m2 ) { idSIMD_Generic::MatX_TransposeMultiplyMatX( dst, m1, m2 ); }
void VPCALL idSIMD_RVV::MatX_LowerTriangularSolve( const idMatX &L, float *x, const float *b, const int n, int skip ) { idSIMD_Generic::MatX_LowerTriangularSolve( L, x, b, n, skip ); }
void VPCALL idSIMD_RVV::MatX_LowerTriangularSolveTranspose( const idMatX &L, float *x, const float *b, const int n ) { idSIMD_Generic::MatX_LowerTriangularSolveTranspose( L, x, b, n ); }
bool VPCALL idSIMD_RVV::MatX_LDLTFactor( idMatX &mat, idVecX &invDiag, const int n ) { return idSIMD_Generic::MatX_LDLTFactor( mat, invDiag, n ); }

#endif
