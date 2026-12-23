// #178 mask override. No wave intrinsics or fixed wave width.
RWTexture2D<uint> mask : register(u0, space2);
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    if (lane == 0 && group.z == 0) {
        uint w, h;
        mask.GetDimensions(w, h);
        if (group.x < w && group.y < h) mask[group.xy] = 0;
    }
}
