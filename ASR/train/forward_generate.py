import torch
def forward_atten(self, x, cache_kv):
    q = self.q(x).reshape(1, 1, 12, 64).transpose(1, 2) * 0.125
    k = self.k(x).reshape(1, -1, 12, 64).transpose(1, 2)
    v = self.v(x).reshape(1, -1, 12, 64).transpose(1, 2)

    if cache_kv:
        k = torch.cat([cache_kv[0], k], dim=2)
        v = torch.cat([cache_kv[1], v], dim=2)

    cache_kv = k, v

    q = q.reshape(12, -1, 64)
    k = k.reshape(12, -1, 64)
    v = v.reshape(12, -1, 64)

    atten = q.bmm(k.transpose(1, 2)).softmax(dim=-1).bmm(v)

    atten = atten.reshape(1, 12, 1, 64).transpose(1, 2).reshape(1, 1, 768)

    atten = self.out(atten)

    return atten, cache_kv



def forward_cross_atten(self, x, kv, cache_kv):
    q = self.q(x).reshape(1, 1, 12, 64).transpose(1, 2) * 0.125
    if cache_kv:
        k, v = cache_kv
    else:
        k = self.k(kv).reshape(1, -1, 12, 64).transpose(1, 2)
        v = self.v(kv).reshape(1, -1, 12, 64).transpose(1, 2)
        cache_kv = k, v

    q = q.reshape(12, -1, 64)
    k = k.reshape(12, -1, 64)
    v = v.reshape(12, -1, 64)

    atten = q.bmm(k.transpose(1, 2)).softmax(dim=-1).bmm(v).reshape(
        1, 12, 1, 64).transpose(1, 2).reshape(1, 1, 768)

    atten = self.out(atten)

    return atten, cache_kv



def forward_layer(self, x, kv, cache_kv):
    next_cache_kv = ()

    res = x
    x, _cache = forward_atten(self.atten,
                              self.norm1(x),
                              cache_kv=cache_kv[:2] if cache_kv else None)
    x = x + res
    next_cache_kv += _cache

    res = x
    x, _cache = forward_cross_atten(
        self.cross_atten,
        self.norm2(x),
        kv,
        cache_kv=cache_kv[2:] if cache_kv else None)
    x = x + res
    next_cache_kv += _cache

    return self.s(x) + x, next_cache_kv



def forward_decoder(self, x, kv, cache_kv):
    pos_offset = cache_kv[0][0].shape[2] if cache_kv else 0

    x = self.embed(x) + self.embed_pos.weight[pos_offset:pos_offset +
                                              x.shape[1]]

    next_cache_kv = []
    for i, layer in enumerate(self.layer):
        x, _cache = forward_layer(layer, x, kv,
                                  cache_kv[i] if cache_kv else None)
        next_cache_kv.append(_cache)

    return self.norm(x), tuple(next_cache_kv)
