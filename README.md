# Psychohistory · Closed-book forecasting

Can Language Models Anticipate Societal Crises Beyond Their Training Horizon?

## Rodar no cluster

Extraia na raiz de historic_llms. Submeta a partir dessa raiz no cluster. O ambiente usa o Python 3.12 ou 3.11 do nó, pip --target, cache persistente por versão em ~/pylibs/historic-* e HF_HOME em data/huggingface por padrão. Requer acesso externo na primeira instalação e no download do modelo. Reserve espaço para o checkpoint de 53 GB e as dependências. O teste inicial instala o ambiente e testa a GPU sem carregar pesos.

```bash
mkdir -p logs
unset SBATCH_GRES SBATCH_QOS SBATCH_PARTITION
sbatch a100_check.slurm
```

Após A100/CUDA PREFLIGHT PASSED em logs/a100_check-JOBID.out rode o piloto. Confira logs/psychohistory-JOBID.out e .err antes da execução completa. O piloto verifica a inferência em 32 perguntas.

```bash
sbatch run.slurm --output pilot --limit 32
```

### Uma GPU com avaliação automática

```bash
sbatch run.slurm
```

### Três GPUs independentes com avaliação automática

```bash
job=$(sbatch --parsable --array=0-2 run.slurm)
sbatch --dependency=afterok:${job%%;*} evaluate.slurm
```

Use o mesmo comando para retomar uma execução interrompida. A cada 256 perguntas completas o programa sincroniza o JSONL em disco. Cada linha armazena uma pergunta com suas quatro variantes. Na retomada, o programa descarta e recalcula a linha final se faltar a quebra de linha. Use um novo --output para migrar da versão anterior. Mantenha a mesma divisão e não rode duas cópias do mesmo shard simultaneamente. Para mudar batch, código ou divisão escolha outro --output. Para avaliar separadamente use sbatch evaluate.slurm NOME, com o diretório de saída como argumento opcional.

## Desenho

- Origem única no início de 1931, 64 Estados membros do sistema COW em 31/12/1930, 2.016 pares não ordenados. Nomes históricos em build.py. Todos os horizontes inteiros de 1 a 20 anos, inclusive. Para h=20 o período é 1931–1950.
- Cada linha de data/questions.csv identifica uma tarefa por tipo, códigos COW e horizonte. O modelo recebe apenas o texto gerado por prompts(). Sem exemplos, jornais, justificativas ou treinamento. data/labels.csv fica separado até a avaliação.
- y indica pelo menos um início diádico na janela. MID inclui ameaça, demonstração ou uso de força. Guerra usa a data inicial da participação do par na base de guerras. As tarefas podem se sobrepor. A primeira data anual em 1931–1950 serve para auditoria. Linhas anuais repetidas e direções invertidas contam uma só vez por par e ano inicial. O registro Itália–Bulgária com warendyr=19118 é tratado pelo campo year de participação anual. Um episódio iniciado antes da janela não conta como novo.
- Coorte fixa. Estados que deixam o sistema permanecem no denominador. Um zero significa ausência de novo registro para aqueles códigos. Exposição incompleta e mudanças de soberania podem afetar horizontes longos. Pares da mesma guerra e horizontes cumulativos são dependentes. Números de positivos representam pares, não guerras independentes.
- Duas formulações com respostas Yes/No e likely/unlikely, nas duas ordens de países. Cada resposta tem log-verossimilhança condicional somada sobre todos os tokens, incluindo espaço inicial. A média das quatro diferenças de log-verossimilhança passa pela sigmoide. Esses escores zero-shot não foram calibrados e podem variar com comprimento das respostas. Nenhuma restrição de monotonicidade é imposta.
- results/part-*.jsonl contém prompts, alternativas e log-verossimilhanças. predictions.csv junta rótulos e escores por pergunta. metrics.csv apresenta por tarefa e horizonte AUROC, average precision, prevalência, Brier e log loss. history usa o número de anos distintos com início anterior a 1931 como baseline de ranking. A prevalência serve como referência para AP. Métricas de ranking ficam vazias com classe única. Interprete com cuidado os horizontes curtos, sobretudo guerra em 1931 com um só par positivo.
- Para reprocessar execute python build.py. URLs e hashes dos três arquivos em data/sources.json. Os ZIPs originais serão baixados se ausentes. O teste offline usa o dataset real com logits artificiais temporários. Nenhum score de teste é gravado em results/.

## Fontes e atribuição

Correlates of War Project. State System Membership 2024, Dyadic MIDs 4.02 e Directed Dyadic Interstate War Dataset. Consulte as instruções de citação e os codebooks das versões usadas antes de publicar.

- https://correlatesofwar.org/data-sets/state-system-membership/
- https://correlatesofwar.org/data-sets/mids/
- https://correlatesofwar.org/data-sets/cow-war/
- https://github.com/talkie-lm/talkie
- https://huggingface.co/talkie-lm/talkie-1930-13b-base

## Ideia registrada para Task B

Editar minimamente os textos de jornais para alterar um fator histórico candidato de cada vez, mantendo data, entidades, estilo e demais informações. Comparar original, edição que aumenta ou reduz o fator e edição placebo de extensão semelhante. Registrar a mudança pareada de log-odds, auditar coerência histórica e confrontar a direção do efeito com a historiografia. Mede influência sobre a previsão do modelo. Reservar essas intervenções para o experimento com contexto.
