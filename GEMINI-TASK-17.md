# Tarefa 17: trazer as correções novas da emulação de mesh do cgz12345

## O problema (o que o usuário vê na GTX 1050 Ti)
- Troncos de árvore "quebrados" em blocos, com pedaços pretos ou fora do lugar.
- Folhagem borrada e geometria estranha.
- O chão na sombra fica preto em alguns lugares.

A nossa base usa a emulação de mesh shaders (compute) do patch no-mesh do cgz12345. Ele acabou de publicar 4 correções que tratam exatamente da exatidão da emulação.

## O que trazer
Repositório local (só leitura): `C:\GTA6-ssd\forks\cgz-nomesh-patch` (a pasta `larp/` dele é o larp com o patch aplicado; `patches/larp-nomesh-compat.patch` é o patch inteiro). Commits, do mais antigo para o mais novo:
1. `263f263`: "Fix mesh emulation correctness". Cobre:
   - parse de PSV0;
   - mapeamento de semânticas;
   - loads raw inteiros;
   - culling de índice inválido;
   - limites de capacidade e de compact;
   - ordem das UAVs;
   - batching de efeitos colaterais.

   Arquivos: `crates/larp-gpu/src/draw.rs`, `mesh_emu.rs`, `pipeline/host.rs`, `crates/larp-shader/src/emit/lower.rs`, `emit/mesh_emu.rs`, `emit/shader.rs`, `lib.rs`.
2. `1c12db3`: address-copy reactivation + aliasing de memória da GPU (`crates/larp-gpu/src/memory.rs`, `wcheap.rs`).
3. `9ece0cd`: fence do anel compartilhado entre filas + caminhos indirect/compact (`draw.rs`, `host.rs`, `mesh_emu.rs`).
4. `fe96bba`: "preserve native interpolation and optimize equivalent mesh work" (`mesh_emu.rs`, `emit/lower.rs`, `emit/mesh_emu.rs`, `lib.rs`).

Use `git -C C:/GTA6-ssd/forks/cgz-nomesh-patch show <commit> -- larp/` para ver cada mudança.

## Como fazer
- Trabalhe em `C:\GTA6-ssd\forks\larp-gemini2`, branch `gemini-cgzfix` (já criado a partir de `nomesh-pascal-v2` = LarpCity 1.3.1-rc.3 + as nossas mudanças).
- Aplique as 4 mudanças **à mão** nos nossos arquivos. O nosso código já tem uma versão anterior do patch dele, mais as nossas mudanças, que você **não pode perder**:
  - a variante só-posição (`position_only`);
  - `LARP_SKIP_SHADOW_MESH`;
  - `LARP_MESH_EMU_COMPACT/SLOTS/MB`;
  - o campo `Stage.own`;
  - as variáveis de VRAM;
  - os shaders no-RT.

  Quando o código dele e o nosso divergirem, mantenha as duas coisas.
- O que for correção de bug (resultados errados, corrida entre filas, índice inválido) fica **ligado**: é para a imagem ficar certa. As chaves de diagnóstico dele ficam como ele fez (desligadas por padrão).
- Ignore o que for só de AMD/RDNA1 se não se aplicar à NVIDIA, mas não quebre isso.

## Regras
- Mexa só em arquivos dentro de `C:\GTA6-ssd\forks\larp-gemini2`. Não faça commit.
- Comentários em inglês; `// SAFETY:` em todo `unsafe`.
- Comandos liberados (use exatamente assim, e nenhum outro):
  - `C:/Users/SnyX/AppData/Local/Temp/larp-gemini2-check.bat`
  - `C:/Users/SnyX/AppData/Local/Temp/larp-gemini2-test-gpu.bat`
  - `C:/Users/SnyX/AppData/Local/Temp/larp-gemini2-test-shader.bat`
  - `git status --short`
  - `git diff`
  - `git -C C:/GTA6-ssd/forks/cgz-nomesh-patch show <commit>` (pode acrescentar `--stat` ou ` -- <caminho>`)
- Para ler e escrever arquivos, use as suas ferramentas de arquivo.
- Rode o check e os testes de gpu e shader, **espere terminar**, corrija o que falhar e só então escreva o relatório.

## Quando terminar
Escreva `GEMINI-REPORT-17.md` com:
- o que trouxe de cada commit;
- o que deixou de fora e por quê;
- os conflitos com o nosso código e como resolveu;
- o resultado do check e dos testes;
- "Próximo passo": muda shaders? (se sim, precisa de pré-carga nova); o que olhar no jogo (troncos, folhagem, chão).
