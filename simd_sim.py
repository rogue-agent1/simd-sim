#!/usr/bin/env python3
"""SIMD simulation: vectorized ops on packed data (SSE/AVX style)."""
import sys, struct, math

class SIMDReg:
    def __init__(self, width=4): self.data = [0.0]*width; self.w = width
    @classmethod
    def from_values(cls, *vals):
        r = cls(len(vals)); r.data = list(vals); return r
    @classmethod
    def broadcast(cls, val, width=4):
        r = cls(width); r.data = [val]*width; return r
    def __add__(s,o): return SIMDReg.from_values(*[a+b for a,b in zip(s.data,o.data)])
    def __mul__(s,o): return SIMDReg.from_values(*[a*b for a,b in zip(s.data,o.data)])
    def __sub__(s,o): return SIMDReg.from_values(*[a-b for a,b in zip(s.data,o.data)])
    def dot(s,o): return sum(a*b for a,b in zip(s.data,o.data))
    def hadd(s): return sum(s.data)
    def sqrt(s): return SIMDReg.from_values(*[math.sqrt(max(0,x)) for x in s.data])
    def min(s,o): return SIMDReg.from_values(*[min(a,b) for a,b in zip(s.data,o.data)])
    def max(s,o): return SIMDReg.from_values(*[max(a,b) for a,b in zip(s.data,o.data)])
    def fma(s,o,c): return SIMDReg.from_values(*[a*b+cc for a,b,cc in zip(s.data,o.data,c.data)])
    def __repr__(s): return f"[{', '.join(f'{v:.2f}' for v in s.data)}]"

def simd_dot_product(a, b, n):
    total = 0.0
    for i in range(0, n-3, 4):
        va = SIMDReg.from_values(*a[i:i+4])
        vb = SIMDReg.from_values(*b[i:i+4])
        total += va.dot(vb)
    for i in range(n - n%4, n): total += a[i]*b[i]
    return total

def main():
    a = SIMDReg.from_values(1,2,3,4); b = SIMDReg.from_values(5,6,7,8)
    print(f"  a={a}, b={b}")
    print(f"  a+b={a+b}"); print(f"  a*b={a*b}"); print(f"  dot={a.dot(b)}")
    print(f"  sqrt(b)={b.sqrt()}"); print(f"  hadd(a)={a.hadd()}")
    # Vectorized dot product
    import random; random.seed(42)
    va = [random.random() for _ in range(1000)]
    vb = [random.random() for _ in range(1000)]
    result = simd_dot_product(va, vb, 1000)
    scalar = sum(a*b for a,b in zip(va,vb))
    print(f"  SIMD dot(1000): {result:.6f}")
    print(f"  Scalar dot(1000): {scalar:.6f}")
    print(f"  Match: {abs(result-scalar) < 1e-10}")

if __name__ == "__main__": main()
