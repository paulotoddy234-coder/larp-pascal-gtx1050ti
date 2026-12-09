# Relatório da Tarefa 17: correções da emulação de mesh do cgz12345

Branch de trabalho: `gemini-cgzfix` em `C:\GTA6-ssd\forks\larp-gemini2` (sem commit, conforme pedido).

## 1. O que foi trazido de cada commit

### Commit 1 (`263f263`): "Fix mesh emulation correctness"
- **`crates/larp-shader/src/emit/mesh_emu.rs`**:
  - Corrigido o parser de `PSV0` (`psv_input_interps`) usando `info_size >= 36`, `in_count` no offset 28, `sig_size >= 16` e os offsets reais dos campos da assinatura de entrada.
  - Corrigido o mapeamento de semânticas (`find_mesh_output`): agora procura por semântica nos dois conjuntos (`vertex_outputs` e `prim_outputs`) antes de cair no fallback por linha/coluna empacotada, evitando que uma semântica de primitiva seja mascarada por outro atributo na mesma linha de vértice.
  - Rejeição explícita quando o mesh shader não tem `SV_Position` completo de 4 componentes (em vez de sintetizar uma posição falsa `(0,0,0,0)`).
  - Leitura de índices empacotados e atributos inteiros via `rawBufferLoad.i32` (evitando `rawBufferLoad.f32` + bitcast que corrompe padrões de NaN/inteiros).
  - Culling de toda a primitiva quando qualquer um dos 3 índices de vértice passa de `max_vertices` (`IUGE`).
  - Chave diagnóstica opcional `LARP_MESH_EMU_GUARD_POS=1` (desligada por padrão) para descartar triângulos com NaN/Inf em qualquer canto de `SV_Position`.
  - Adicionados os testes unitários `psv_input_interpolation_round_trip` e `primitive_semantic_wins_over_vertex_row_alias`.
- **`crates/larp-shader/src/emit/lower.rs`**:
  - Chave diagnóstica opcional `LARP_MESH_EMU_CLEAR=1` (desligada por padrão) no `mesh_emu_prologue` (`mesh_emu_clear_record`), inicializando registros de vértice/primitiva com posição fora da tela `(-2, -2, -2, 1)`.
- **`crates/larp-shader/src/emit/shader.rs`**:
  - Chave diagnóstica opcional `LARP_HEAP_NONUNIFORM` (desligada por padrão) em `heap_handle`.
- **`crates/larp-shader/src/lib.rs`**:
  - Registradas em `SWITCHES` as chaves de tradução adicionadas (`LARP_HEAP_NONUNIFORM`, `LARP_MESH_EMU_CLEAR`, `LARP_MESH_EMU_GUARD_POS`, além de `LARP_PS_COLOR_SCALE` do commit 4) para entrar na assinatura do cache de shaders.
- **`crates/larp-gpu/src/pipeline/host.rs`**:
  - Chave diagnóstica opcional `LARP_MESH_EMU_VALIDATE_VS=1` (desligada por padrão) para validar com `dxil.dll` o vertex shader `unpack_vs` gerado antes da criação do PSO.
- **`crates/larp-gpu/src/mesh_emu.rs`**:
  - `bounded_group_cap` (retorna `0` quando o slot não comporta um grupo, sem fazer `clamp(1, ...)` indevido) e chave diagnóstica opcional `LARP_MESH_EMU_GROUP_CAP`.
  - `uav_barrier_all` no caminho `use_compact` quando há indiretos, e saturação do contador de índices + escrita limitada a múltiplos de 3 no shader HLSL `COMPACT_SOURCE`.
  - Marcadores `note_dred` e chave diagnóstica opcional `LARP_MESH_EMU_SKIP_DRAW=1` (desligada por padrão).
  - Teste unitário `mesh_group_cap_never_exceeds_allocation`.
- **`crates/larp-gpu/src/draw.rs`**:
  - Rejeição de `cap == 0`, rejeição de `stride`/endereços desalinhados no caminho indireto, `safe_max` calculado sem estreitar antes de limitar, exclusão de estágios com `stores_images` do batching, marcadores `note_dred` no caminho imediato e suporte a `skip_draw()`.

### Commit 2 (`1c12db3`): "Fix address-copy reactivation and isolate GPU-owned memory aliasing"
- **`crates/larp-gpu/src/memory.rs`**:
  - Busca exata da página inteira (`crate::shadow::find(start, PAGE).filter(whole)`) ao mapear o diretório de endereços.
  - Época separada `refresh_epoch` (avançada quando uma cópia nova é numerada, órfãs são liberadas ou uma cópia ociosa volta a ser nomeada via `mark_named`).
  - Cópias puladas por estarem ociosas (`idle(used, now)` usando `saturating_sub`) não são mais marcadas em `list.first_use` antes do pulo, permitindo o refresh correto quando voltarem a ficar ativas na mesma command list.
  - Chave diagnóstica opcional `LARP_MEMORY_REFRESH_IDLE=1` (desligada por padrão).
  - Teste unitário `naming_an_idle_copy_reopens_the_refresh_epoch_once`.
- **`crates/larp-gpu/src/wcheap.rs`**:
  - Chave diagnóstica opcional `LARP_WCHEAP_MIRROR=1|all` (desligada por padrão) para testar fallback espelhado de buffers no heap write-combined.
  - Teste unitário `write_combined_heap_mirror_modes_are_explicit`.

### Commit 3 (`9ece0cd`): "fix(mesh): fence shared ring across queues and harden indirect and compact paths"
- **`crates/larp-gpu/src/host.rs`**:
  - Sincronização entre filas (gráficos e compute) para o anel compartilhado `mesh_emu`: `Host::mesh_emu_fence`, `HostList::mesh_emu_used` (marcado em `mesh_emu_take_output`, limpo em `clear`), ordenação `self.order(queue, self.mesh_emu_fence[other], WHY_SHARED)` antes de submeter listas que tocaram `mesh_emu` e registro do fence após o sinal.
  - Limite de lote em `mesh_emu_push` usando `crate::mesh_emu::batch_limit()`.
- **`crates/larp-gpu/src/draw.rs`**:
  - Falha explícita em `bind_inner` quando `SLOT_STRIDES` ou `SLOT_SHIFTS` falta em pipeline `mesh_emu`; fallback para o buffer de zeros em CBVs ausentes de `mesh_emu` (evitando herdar bindings velhos).
  - `mesh_emu_batch_safe`: impede deferir em batch estágios que acessam memória por endereço (`plan.memory`), estruturas RT (`plan.structures`, `heap_structures`, `walks_listed`), stores ou `root_uavs`.
  - Endurecimento de `resolve_stage_for_batch`, `execute_indirect_mesh_emulated` e `execute_indirect` com `safe_indirect_count`, checagem de cobertura de argumentos/contador e tamanho exato `stride * (records - 1) + 4`.
- **`crates/larp-gpu/src/mesh_emu.rs`**:
  - `batch_limit()` (`LARP_MESH_EMU_BATCH_LIMIT`, padrão igual ao número de slots ativos), `safe_indirect_count()`, `compact_fits()`.
  - Fallback automático de `use_compact` se o buffer de compactação não comportar todos os triângulos ou exceder o limite de dispatch D3D12 (65535 grupos).
  - Corrigido o aliasing de UAV no `PREP_COMPACT` para draws diretos (passa `slot.indirect_va` no UAV 2 e transiciona `slot.indirect` de forma consistente com indiretos).
  - Quando `LARP_MESH_EMU_COMPACT` não está ligado (e não foi zerado com `=0`), reduz a alocação de `compact` de 2 MiB para 64 KiB por slot.
  - Teste unitário `mesh_indirect_count_and_compact_capacity_are_bounded`.

### Commit 4 (`fe96bba`): "preserve native interpolation and optimize equivalent mesh work"
- **`crates/larp-shader/src/emit/lower.rs`**:
  - Em GPUs sem barycentrics nativos (`super::no_barycentrics()`, que é o caso da GTX 1050 Ti / Pascal): preserva o modo nativo de interpolação (`perspective`, `linear`, `centroid`, `sample`) para atributos lidos também por vértice em vez de forçar `perspective-center` (modo 2), e retorna a base interpolada com diferenças 0 no fallback.
  - Chave diagnóstica opcional `LARP_PS_COLOR_SCALE=<hash16>:<escala>` (desligada por padrão) para escalar `SV_Target0.rgb` em float de um PS específico, com teste unitário `ps_color_scale_requires_exact_hash_and_finite_value`.
- **`crates/larp-shader/src/emit/mesh_emu.rs`**:
  - Remove a checagem/clamp redundante de `v_idx < max_vertices` em `draw_bb` (pois os 3 cantos já foram validados no bloco de entrada) e move a leitura da env var `LARP_MESH_EMU_GUARD_POS` para fora do loop `0..3`.
- **`crates/larp-gpu/src/mesh_emu.rs`**:
  - `same_stage_bindings` e `same_gfx_bindings`: nas Fases 2 (CS) e 3 (GFX) do `flush_batch`, pula chamadas redundantes de root constants / CBV / SRV / tables quando o PSO, root signature e todos os bindings são exatamente iguais ao draw anterior (mantendo sempre os bindings por slot de `output_va`, `direct_base` e `dummy_srv_va`).
  - Teste unitário `mesh_root_binding_comparison_requires_exact_match`.

### Correção auxiliar em teste pré-existente
- **`crates/larp-shader/src/emit/rayquery.rs`**:
  - Adicionado `mesh_emu: None` no construtor de teste `HostShader` (linha 676), que estava impedindo a compilação da suíte de testes de `larp-shader` desde o merge do LarpCity 1.3.1-rc.3.

---

## 2. O que foi deixado de fora e por quê

- **`LARP_MESH_EMU_COHERENT_VIEWS` (commit `263f263`, `crates/larp-shader/src/emit/lower.rs`)**:
  - Dependia da política `LARP_COHERENT_VIEWS` / `host_is_amd()` específica de AMD RDNA1 que não existe na nossa base LarpCity 1.3.1-rc.3 (nem se aplica à GTX 1050 Ti NVIDIA).
- **`LARP_MESH_EMU_HEAP_FIRST_LANE` (commit `263f263`, `crates/larp-shader/src/emit/shader.rs`)**:
  - Dependia de `heap_first_lane_enabled()` e `heap_handle_with_first_lane()` (workaround AMD RDNA1 de um fork anterior), ausentes na nossa base LarpCity 1.3.1-rc.3.
- **Documentação interna `docs/rdna1-audit-testing.md` e `patches/larp-nomesh-compat.patch`**:
  - Arquivos do repositório do patch do cgz12345, fora do código-fonte de `crates/`.

---

## 3. Conflitos com o nosso código e como foram resolvidos

1. **Economia de VRAM da GTX 1050 Ti (`LARP_MESH_EMU_COMPACT=0`, `LARP_MESH_EMU_SLOTS`, `LARP_MESH_EMU_MB`) em `crates/larp-gpu/src/mesh_emu.rs` e `host.rs`**:
   - Mantidos intactos `parse_alloc_compact`, `alloc_compact_enabled`, `parse_ring_slots`, `active_ring_slots`, `parse_output_mb` e `Slot.compact: Option<ID3D12Resource>`.
   - Em `create_buffers`: se `LARP_MESH_EMU_COMPACT=0` (`!alloc_compact`), continua alocando `0` bytes (`slot.compact = None`); se não estiver definido (`!compact_enabled()`), aplica a redução do commit 3 para `64 KiB` por slot; se `=1`, usa `COMPACT_FALLBACK_SIZES`.
   - Em `batch_limit()`: o padrão usa `active_ring_slots()` (em vez de `RING` fixo) e o valor de `LARP_MESH_EMU_BATCH_LIMIT` é limitado a `active_ring_slots()`, garantindo compatibilidade total com `LARP_MESH_EMU_SLOTS=32`.
   - Em `flush_batch`: preservados todos os `slot.compact.as_ref()`, os contadores `STAT_*` e os marcadores `crate::cardzones::own(...)`.
2. **Pulo de sombras distantes (`LARP_SKIP_SHADOW_MESH`) e contadores em `crates/larp-gpu/src/draw.rs`**:
   - Mantidos intactos `self.is_shadow_mesh_pass()`, `STAT_SHADOW_SKIP`, `STAT_DIRECT_*` e `STAT_INDIRECT_*`.
3. **Variante só-posição (`position_only`) em `crates/larp-gpu/src/pipeline/host.rs` e `crates/larp-shader/src/emit/lower.rs`**:
   - Mantida intacta (`position_only_translated()` no CS de pipelines sem PS e `POSITION_ONLY` em `store_mesh_emu_outputs`). O `mesh_emu_clear_record` usa os tamanhos e offsets reais de `m.vertex_dwords` / `m.prim_dwords`, sendo totalmente compatível com `position_only`.
4. **Máscara de índice com flags de aresta (`LARP_MESH_EDGE_FLAGS`) em `crates/larp-shader/src/emit/lower.rs`**:
   - Mantida intacta em `emit_indices_emu` (`super::corner_index_mask()`).
5. **Shaders sem RT (`no-rt/`) e variáveis de VRAM/RAM**:
   - Nenhum código de shaders no-RT nem das chaves de VRAM/RAM foi alterado ou removido.

---

## 4. Resultado do check e dos testes

- `C:/Users/SnyX/AppData/Local/Temp/larp-gemini2-check.bat`: **PASSOU** (0 erros; apenas 2 avisos pré-existentes em `host.rs:2889` de `WINE_SHADER_CAPS` / `shader_caps_refusal`).
- `C:/Users/SnyX/AppData/Local/Temp/larp-gemini2-test-shader.bat`: **PASSOU** — **110 passed, 0 failed, 4 ignored** (incluindo os novos testes `psv_input_interpolation_round_trip`, `primitive_semantic_wins_over_vertex_row_alias` e `ps_color_scale_requires_exact_hash_and_finite_value`).
- `C:/Users/SnyX/AppData/Local/Temp/larp-gemini2-test-gpu.bat`: **PASSOU** — **170 passed, 0 failed, 9 ignored**.
- Novos testes unitários de `larp-gpu` rodados no binário de teste (`mesh_group_cap_never_exceeds_allocation`, `mesh_indirect_count_and_compact_capacity_are_bounded`, `mesh_root_binding_comparison_requires_exact_match`, `naming_an_idle_copy_reopens_the_refresh_epoch_once`, `write_combined_heap_mirror_modes_are_explicit`): **PASSOU** — **5 passed, 0 failed**.

---

## 5. Próximo passo

- **Muda shaders? SIM.** Foram alterados `crates/larp-shader/src/emit/lower.rs` (preservação de interpolação nativa sem barycentrics), `emit/mesh_emu.rs` (PSV0, semânticas, loads inteiros e culling de índice inválido), `emit/shader.rs` e `lib.rs` (`SWITCHES`).
  - Por isso, depois de salvar (commit) e compilar (`tools\larp-gemini2-build.bat` → copiar para `C:\GTA6-ssd\forks\larp-teste\target\release\victory.exe`), **vai precisar rodar uma pré-carga nova (`LARP_PRELOAD=1`, ~10–35 minutos)** antes de testar — lembre de conferir antes se há espaço livre suficiente no SSD `C:`.
- **Variáveis para testar:** nenhuma variável nova precisa ser ligada! Todas as correções de exatidão, interpolação nativa, sincronização do anel entre filas e dedup de bindings já ficam **ligadas por padrão**. (As chaves de diagnóstico `LARP_MESH_EMU_CLEAR`, `LARP_MESH_EMU_GUARD_POS`, `LARP_MESH_EMU_VALIDATE_VS`, `LARP_MESH_EMU_BATCH_LIMIT`, `LARP_WCHEAP_MIRROR`, `LARP_MEMORY_REFRESH_IDLE`, `LARP_PS_COLOR_SCALE` ficam desligadas por padrão e só servem para investigação se ainda aparecer algum defeito.)
- **O que olhar no jogo (na pasta de teste `larp-teste`):**
  1. **Troncos de árvores**: conferir se sumiram os blocos quebrados, pedaços pretos ou geometria esticada/fora do lugar.
  2. **Folhagem e vegetação**: ver se a geometria e as texturas/UVs melhoraram (menos piscada ou distorção).
  3. **Chão e sombras**: conferir se o chão continua colorido com a luz do céu e sem manchas pretas novas.
  4. **FPS e estabilidade**: comparar o FPS grande e o 1% low no painel F9 no mesmo lugar do teste anterior (e ver se roda liso sem fechamento nem travadas extras).
