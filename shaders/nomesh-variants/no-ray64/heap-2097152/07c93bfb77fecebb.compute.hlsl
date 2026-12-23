// One physical wave, two logical Wave32s sharing the original group LDS.
// Evaluate both masked reductions before selecting the calling half.
uint half_base() { return WaveGetLaneIndex() & 32u; }
uint4 ballot32(bool pred) {
    uint4 bits = WaveActiveBallot(pred);
    return uint4(half_base() == 0 ? bits.x : bits.y, 0, 0, 0);
}
uint first32(uint v) {
    uint lane = firstbitlow(ballot32(true).x);
    return WaveReadLaneAt(v, half_base() + lane);
}
uint min32(uint v) {
    bool lo = half_base() == 0;
    uint a = WaveActiveMin(lo ? v : 0xffffffffu);
    uint b = WaveActiveMin(lo ? 0xffffffffu : v);
    return lo ? a : b;
}
float min32(float v) {
    bool lo = half_base() == 0;
    float a = WaveActiveMin(lo ? v : asfloat(0x7f800000u));
    float b = WaveActiveMin(lo ? asfloat(0x7f800000u) : v);
    return lo ? a : b;
}
float sum32(float v) {
    bool lo = half_base() == 0;
    float a = WaveActiveSum(lo ? v : 0.0);
    float b = WaveActiveSum(lo ? 0.0 : v);
    return lo ? a : b;
}
#define WaveSize(n) WaveSize(64)
#define WaveGetLaneIndex() (WaveGetLaneIndex() & 31u)
#define WaveReadLaneAt(v, lane) WaveReadLaneAt((v), half_base() + ((lane) & 31u))
#define WaveReadLaneFirst first32
#define WaveActiveBallot ballot32
#define WaveActiveMin min32
#define WaveActiveSum sum32
#include "../../no-ray/heap-2097152/07c93bfb77fecebb.compute.hlsl"
