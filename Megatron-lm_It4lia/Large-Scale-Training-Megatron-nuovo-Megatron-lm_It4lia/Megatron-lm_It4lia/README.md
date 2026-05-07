# Large Scale Training


## Megatron-LM Training on HPC
 
Questa cartella contiene gli script necessari per eseguire il pre-training di Large Language Models (LLM) su cluster HPC usando [Megatron-LM](https://github.com/NVIDIA/Megatron-LM). Sono incluse configurazioni per **LLaMA 3 8B** e **Qwen 30B-A3B**.
 
---
 
## Struttura della cartella
 
```
.
├── create_container.sh              # Scarica il container Singularity
├── download_fw10BT.py               # Script Python per scaricare il dataset FineWeb
├── download_fw.sh                   # Job script SLURM per lanciare il download del dataset
├── tokenize_preprocess_data.sh     # Preprocessing e tokenizzazione del dataset
├── launch_megatron.sh               # Script principale per lanciare il training con Megatron-LM
├── configs/
│   ├── Llama3-8B.yaml               # Configurazione parallelismo per LLaMA 3 8B
│   └─ ─Qwen3-30B-A3B.yaml             # Configurazione parallelismo per Qwen 32B
└── README.md
```
 
---
 
## Workflow step-by-step
 
### 1. Scaricare il container
 

Per scaricare il container NVIDIA contenten l'ambiente Pytorch + Megatron LM preconfigurato è possibile modificare il file ``` create_container.sh```, inserendo la propria Key di NVIDIA a riga 15 e il nome del container che si intende scaricare a riga 16. Suggeriamo il 26.02 (nvcr.io/nvidia/nemo:26.02). Il container viene salvato localmente in formato `.sif` (Singularity Image File) da usare nei job SLURM. Per scaricare il container, controlla che la partizione scelta sia: "ldr_all_serial".
 

```bash
sbatch create_container.sh
```
### 2. Scaricare il dataset
 
Il dataset utilizzato è **FineWeb**, nello specifico il subset da 10 miliardi di token (10TB). Per eseguire il download:


```bash
sbatch download_fw.sh
```

 
`download_fw.sh` lancia `download_fw_10BT.py` come job sul cluster. Per scaricare un altro dataset, è possibile modificare `download_fw_10BT.py` e indicare all'interno del file il dataset di Huggingface desiderato. 
 
---
 
### 3. Preprocessing e tokenizzazione
Una volta scaricato il dataset, è necessario tokenizzarlo. Per fare ciò, è necessario scaricare preventivamente il tokenizer desiderato con git-lfs: 

```bash
 module load git-lfs
 git-lfs clone https://huggingface.co/google/gemma-3-27b-it
```
Una volta scaricato il tokenizer, esegui: 
 
```bash
sbatch tokenize_preprocess_data.sh
```
 
Questo script esegue la pipeline di preprocessing di Megatron-LM sul dataset scaricato:
 
- Tokenizza il testo grezzo usando il tokenizer (es. LLaMA 3 o Qwen)
- Converte i dati nel formato binario `.bin` + `.idx` richiesto da Megatron-LM per il durante il training
- Il preprocessing è parallelizzabile (workers configurabili nello script)

 
### 4. Configurare e lanciare il training
 
Prima di lanciare, **modificare i parametri di parallelismo e training** nel file di config appropriato:
 
| Modello | Config |
|---|---|
| LLaMA 3 8B | `configs\Llama3-8B.yaml` |
| Qwen 32B | `configs\Qwen3-30B-A3B.yaml` |
 
Poi lanciare il training:
 
```bash
sbatch launch_megatron.sh
```
 
`launch_megatron.sh` legge e processa il config selezionato, avviando Megatron-LM all'interno del container.
 
Modifica i file config per configurare la propria strategia di training. 
 
## Parallelismo in Megatron-LM:
 
Addestrare modelli da miliardi di parametri richiede di distribuire il lavoro su centinaia di GPU. Megatron-LM supporta diverse strategie di parallelismo che possono essere combinate tra loro.
 
### Terminologia
 
Alcune definizioni utili:
 
- **Nodo**: una macchina fisica del cluster, contenente N GPU (4 GPU su Leonardo)
- **World size**: numero totale di GPU usate nel job (`num_nodes × gpus_per_node`)
- **Grado di parallelismo**: quante GPU partecipano a uno specifico tipo di parallelismo
Il prodotto di tutti i gradi di parallelismo deve essere uguale alla world size:
 
```
TP × PP × CP × DP = World Size
```
 
---
 
### Tensor Parallelism (TP)
 
Il **Tensor Parallelism** suddivide in chunks i singoli layer del modello tra più GPU. Le GPU che partecipano allo stesso gruppo TP devono comunicare ad ogni forward pass, scambiando tensori parziali tramite operazioni `all-reduce`.
 
**Vincolo:** le GPU di uno stesso gruppo TP devono essere sullo stesso nodo fisico, perché la latenza della comunicazione inter-nodo (InfiniBand) è troppo alta per i frequenti scambi richiesti. Il grado di TP è quindi limitato al numero di GPU per nodo.
 
```
TP ≤ gpus_per_node
```


### Pipeline Parallelism (PP)
 
Il **Pipeline Parallelism** suddivide il modello verticalmente: i layer vengono divisi in gruppi (chiamati *stage*), ciascuno assegnato a una diversa GPU. Il dato fluisce attraverso gli stage in sequenza, come in una catena di montaggio.
 
Per nascondere la latenza tra uno stage e l'altro, Megatron-LM usa lo **micro-batch**: ogni batch globale viene diviso in micro-batch più piccoli che vengono processati in pipeline, riducendo il tempo di *pipeline bubble* (GPU idle in attesa dei dati dallo stage precedente).
 
```
num_layers % PP == 0      # I layer devono dividersi equamente tra gli stage
```
 
A differenza del TP, la comunicazione tra stage PP può avvenire tra nodi diversi. 


### Expert Parallelism (EP)
 
Distribuisce gli esperti tra le GPU nei modelli Mixture-of-Experts (MoE). Influisce solo sui layer degli esperti, lasciando inalterata la mappatura del parallelismo del resto del modello. La dimensione dell'EP dovrebbe generalmente essere un divisore esatto del numero di esperti.
 
 
### Data Parallelism (DP)

Il **Data Parallelism** è la forma più classica di parallelismo: ogni gruppo DP replica l'intero modello e processa batch di dati diversi in parallelo. Al termine di ogni step, i gradienti vengono mediati tra tutte le repliche con un `all-reduce`.
 
Il grado di DP è derivato automaticamente dagli altri parametri:
 
```
DP = World Size / (TP × PP × CP)
```
 
Aumentare DP equivale ad aumentare il batch size effettivo del training. In generale, questo approccio è utile quando la batch size usata dal modello è troppo grande per stare su una sola GPU insieme all'intero modello.

#### Fully Sharded Data Parallelism (FSDP)

Strategia di data parallelism in cui gli stati dell'optimizer, gradienti e parametri del modello sono divisi tra i ranks di parallelismo dei dati, fornendo un risparmio di memoria che scala linearmente con la dimensione del DP. Con Megatron-lm è possibile usare `--use-megatron-fsdp`, che può essere combinato con TP, CP e EP perchè le strategie di parallelizzazione operano su diveri gruppi di GPU
 


### Context Parallelism (CP)
 
Il **Context Parallelism** è una strategia necessaria per training con sequenze molto lunghe (es. 32k, 128k token). Il problema è che l'attention ha complessità quadratica nella lunghezza della sequenza: per sequenze lunghe, le matrici di attivazione non stanno in memoria di una singola GPU.
 
CP distribuisce la sequenza di input tra più GPU: ogni GPU processa solo un segmento della sequenza, e le GPU del gruppo CP comunicano le chiavi e i valori (K, V) dell'attention tramite ring attention o operazioni collettive equivalenti.
 
```
sequence_length % CP == 0    # La sequenza deve dividersi equamente
```
 
CP = 1 (default) è sufficiente per sequenze standard. Per sequenze più lunghe, aumentare CP permette di mantenere batch size ragionevoli senza esaurire la memoria.
 
---
 
 
### Riepilogo dei vincoli
 
| Strategia | Vincolo principale 
|---|---|
| **TP** | `TP ≤ GPU per nodo` |
| **PP** | `layers % PP == 0` |
| **CP** | `seq_len % CP == 0` |
| **DP** | Derivato: `World / (TP×PP×CP)` |
| **EP** | `experts % EP == 0` | 
 
 Per modificare questi parametri di parallelizzazione (e tutti gli altri parametri) è necessario modificare direttamente il file config di ogni modello. 
 

## Riferimenti
 
- [Megatron-LM GitHub](https://github.com/NVIDIA/Megatron-LM)
- [Megatron-LM Paper (Shoeybi et al., 2019)](https://arxiv.org/abs/1909.08053)
- [Megatron Core](https://docs.nvidia.com/megatron-core/developer-guide/0.16.0/user-guide/parallelism-guide.html)
- [The Ultra-Scale Playbook: Training LLMs on GPU Clusters](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=high-level_overview)

