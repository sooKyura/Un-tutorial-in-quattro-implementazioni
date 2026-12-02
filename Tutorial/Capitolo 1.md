# Il ciclo dell'Active Inference
Prima di vedere le quattro implementazioni, è utile capire come funziona un agente di Active Inference nel suo insieme. Questo capitolo descrive il ciclo con cui un agente di Active Inference osserva il mondo, aggiorna le proprie credenze, valuta le azioni possibili e agisce.
Lungo il percorso introdurremo i concetti di base che serviranno in tutto il tutorial: modello generativo, credenza, Variational Free Energy (VFE) ed Expected Free Energy (EFE).

---

# 1.1 Perché non bastano le regole fisse

Il modo più semplice di costruire un agente è fargli decidere con regole fissate a mano sulle osservazioni. Per esempio: "se la vibrazione supera una soglia, attiva un sensore; se la temperatura supera un'altra soglia, attiva il raffreddamento". Un approccio di questo tipo è veloce e trasparente, ma ha due limiti:

- Non rappresenta l'incertezza: l'agente non sa distinguere un valore anomalo dovuto a un guasto da uno dovuto al rumore del sensore;
- Non ha un criterio per decidere quando informarsi: raccogliere informazione è utile solo se l'agente è incerto, ma una regola fissa non sa quando lo è.

L'Active Inference affronta entrambi i problemi. L'agente mantiene una credenza probabilistica sullo stato del mondo e sceglie le azioni con un unico criterio, che tiene conto sia dell'informazione sia degli obiettivi. A ogni istante t l'agente ripete questo ciclo:

<a id="figura-11"></a>
![ciclo_active_inference](./Image/ciclo_active_inference.png)
*Figura 1.1 – Il ciclo dell'Active Inference*

Come mostrato in [Figura 1.1](#figura-11), il ciclo si compone di quattro passi:

1. Osservazione: il mondo (processo generativo) produce dati rumorosi o incompleti, che l'agente interpreta attraverso il proprio modello generativo ([sezione 1.2](#12-processo-generativo-e-modello-generativo));
2. Inferenza: aggiorna la sua credenza su quale sia lo stato nascosto del mondo ([sezioni 1.3](#13-inferenza-dalla-likelihood-alla-credenza) e [1.4](#14-variational-free-energy-vfe));
3. EFE: per ogni azione possibile valuta quanta informazione otterrebbe e quanto si avvicinerebbe ai suoi obiettivi ([sezione 1.5](#15-expected-free-energy-efe)); 
4. Azione: esegue l'azione migliore, che cambia il mondo e quindi la prossima osservazione (sezione 1.6).

Nelle sezioni seguenti analizzeremo i quattro passi uno alla volta, introducendo man mano i concetti necessari per capirli.

---

# 1.2 Processo generativo e modello generativo

Bisogna distinguere due oggetti:

- Il processo generativo P è il mondo reale, cioè ciò che produce davvero gli stati e le osservazioni. L'agente non vi ha accesso diretto;
- Il modello generativo Q è la rappresentazione interna che l'agente ha del mondo, cioè la sua ipotesi su come funziona. Ha una struttura che rispecchia quella del processo, ma è soggettivo: può essere sbagliato e va migliorato con l'esperienza.

L'agente vive nel processo generativo, ma ragiona e agisce solo attraverso il suo modello generativo.

Per costruire un modello generativo gestibile si fa un'ipotesi semplificativa, la proprietà di Markov: il futuro dipende solo dal presente, non da tutto il passato. In pratica:

- Per prevedere lo stato successivo bastano lo stato attuale e l'azione appena compiuta, senza conoscere tutta la storia precedente;
- L'osservazione di un istante dipende solo dallo stato di quell'istante: se conoscessimo lo stato attuale, sapere cosa è successo prima non aiuterebbe a prevedere cosa osserverà l'agente.

![modello_generativo](./Image/modello_generativo.png)
*Figura 1.2 – Struttura del modello generativo: prior, transizioni e likelihood*

Grazie a questa ipotesi il modello generativo si scompone in tre pezzi piccoli e semplici da gestire come riportato nella [Figura 1.2](#figura-12):

- Q(s₀): prior iniziale, cioè cosa crede l'agente sullo stato prima di osservare qualsiasi cosa;
- Q(sₜ₊₁ | sₜ, aₜ): modello di transizione, cioè come crede che il mondo evolva quando compie un'azione;
- Q(oₜ | sₜ): likelihood, cioè quali osservazioni si aspetta di ricevere in ciascuno stato.

Moltiplicando questi tre pezzi si ottiene il modello generativo completo, cioè la formula riportata in fondo alla [Figura 1.2](#figura-12). Per ora non serve entrare nei dettagli, ma conviene tenerla a mente: la riprenderemo nelle sezioni successive, quando vedremo come l'agente usa il modello per aggiornare le sue credenze e calcolare la VFE.

I tre pezzi visti finora descrivono come funziona il mondo secondo l'agente. Per agire, però, all'agente serve anche sapere cosa vuole ottenere. Per questo al modello si aggiunge la distribuzione P(o | C), dove C indica la condizione "l'agente sta funzionando". Questa distribuzione non descrive il mondo, ma quali osservazioni l'agente deve ricevere per restare in vita, cioè in uno stato stabile: per esempio, un organismo deve mantenere la temperatura corporea vicina ai 37 °C. Per questo P(o | C) rappresenta anche le preferenze dell'agente, cioè le osservazioni che desidera. Nonostante la lettera P, questa distribuzione appartiene all'agente e non al mondo reale: si indica così per convenzione, perché non descrive come l'agente crede che sia il mondo, ma come vorrebbe che fosse. La vedremo nel dettaglio nella sezione 1.5.

Grazie alla proprietà di Markov, quindi, tutto ciò che l'agente deve fare a ogni istante è mantenere aggiornata la propria credenza sullo stato attuale. Come si costruisce questa credenza a partire dalle osservazioni è proprio il tema della prossima sezione.

---

# 1.3 Inferenza: dalla likelihood alla credenza

Il modello generativo dice "se sono nello stato s, che osservazione mi aspetto?", cioè Q(o | s). All'agente però serve la domanda inversa non vedendo lo stato ma solo l'osservazione: "dato quello che ho osservato, in che stato sono?", cioè Q(s | o). Passare dall'una all'altra si chiama inversione del modello e si fa con il teorema di Bayes:

$$Q(s_t \mid o, a) = \frac{Q(o \mid s_t, a)\ Q(s_t \mid a)}{Q(o \mid a)}$$
> [!NOTE]
> **Da dove viene questa formula.** Il teorema di Bayes non è un oggetto nuovo: si ottiene dal modello completo della [Figura 1.2](#figura-12) guardando un solo istante t. La parte del modello che riguarda quell'istante è:
>
> $$Q(o, s_t \mid a) = Q(s_t \mid a) \cdot Q(o \mid s_t, a)$$
>
> Per la regola del prodotto, la stessa probabilità congiunta si può scrivere anche partendo dall'osservazione:
>
> $$Q(o, s_t \mid a) = Q(o \mid a) \cdot Q(s_t \mid o, a)$$
>
> Le due scritture calcolano la **stessa quantità**, cioè la probabilità che stato e osservazione si verifichino insieme. Se i lati sinistri sono identici, anche i lati destri devono essere uguali:
>
> $$Q(o \mid a) \cdot Q(s_t \mid o, a) = Q(s_t \mid a) \cdot Q(o \mid s_t, a)$$
>
> A noi interessa Q(sₜ | o, a), cioè la credenza sullo stato dopo aver osservato. Per isolarla basta dividere entrambi i lati per Q(o | a), e si ottiene proprio la formula di Bayes.


I tre elementi della formula escono tutti dal modello generativo visto nella sezione ([sezione 1.2](#12-processo-generativo-e-modello-generativo)):

- **Q(o | sₜ, a), likelihood**: quanto bene lo stato spiega ciò che l'agente ha osservato. È direttamente uno dei pezzi del modello generativo. Per la proprietà di Markov l'osservazione dipende solo dallo stato, quindi le azioni non aggiungono informazione e si può scrivere semplicemente Q(o | sₜ).

- **Q(sₜ | a), prior predittivo**: dove l'agente si aspetta di essere adesso, in base a ciò che credeva prima e all'azione che ha compiuto, *prima* di guardare la nuova osservazione.
  
- **Q(o | a), evidenza**: quanto era probabile l'osservazione considerando tutti gli stati in cui l'agente potrebbe trovarsi. Serve a normalizzare i punteggi likelihood × prior dei vari stati, cioè a trasformarli in probabilità che sommano a 1.

> [!NOTE]
> **Come si calcola il prior predittivo.** L'agente prende la credenza che aveva all'istante precedente, q(sₜ₋₁), e la "fa avanzare" di un passo usando il modello di transizione:
>
> $$Q(s_t \mid a) = \sum_{s_{t-1}} Q(s_t \mid s_{t-1}, a_{t-1}) \; q(s_{t-1})$$
>
> In parole: per ogni stato in cui l'agente poteva trovarsi prima, si chiede *"se ero lì e ho fatto questa azione, con che probabilità sono finito in sₜ?"*, e pesa la risposta con quanto credeva di essere davvero in quello stato. Sommando su tutti gli stati precedenti si ottiene la previsione. Al primo istante, quando non c'è ancora una credenza precedente, si usa il prior iniziale Q(s₀).

Il problema è che l'evidenza richiede di sommare (o integrare) su tutti gli stati possibili:

$$Q(o \mid a) = \sum_{s_t} Q(o \mid s_t, a)\, Q(s_t \mid a)$$

Quando lo spazio degli stati diventa grande questo calcolo è intrattabile. Per questo si introduce una distribuzione variazionale q(sₜ), più semplice (per esempio gaussiana o categorica), che fa da credenza dell'agente e approssima il posterior vero. L'obiettivo sarebbe rendere q il più vicina possibile al posterior Q, cioè minimizzare la divergenza di Kullback-Leibler:

$$D_{KL}\big[q(s_t) \ \Vert\ Q(s_t \mid o, a)\big] = \mathbb{E}_q\left[\ln \frac{q(s_t)}{Q(s_t \mid o, a)}\right]$$
> [!NOTE]
> Per la proprietà dei logaritmi, $$\ln \frac{a}{b} = \ln a - \ln b$$, la frazione dentro il logaritmo si può spezzare in una differenza:
>
> $$D_{KL}\big[q(s_t) \\Vert\ Q(s_t \mid o, a)\big] = \mathbb{E}_q\big[\ln q(s_t) - \ln Q(s_t \mid o, a)\big]$$

La KL ha tre proprietà importanti:

- **vale zero** quando le due distribuzioni coincidono;
- **cresce** man mano che si allontanano;
- **non è simmetrica**: scambiare l'ordine delle due distribuzioni cambia il risultato,

$$D_{KL}\big[q \;\Vert\; Q\big] \neq D_{KL}\big[Q \;\Vert\; q\big]$$

Il motivo si vede dalla formula: la media $\mathbb{E}_q$ è calcolata usando q, cioè gli stati vengono "pesati" in base a quanto ci crede q. Se si scambiano le due distribuzioni, i pesi li dà Q, e quindi si misura una cosa diversa. Per questo la KL non è una vera "distanza", ma una **divergenza**.

Il primo termine, ln q(sₜ), non è un problema, perché q l'abbiamo scelta noi e la conosciamo. Il secondo termine, invece, contiene il posterior vero Q(sₜ | o, a), che per il teorema di Bayes ha al denominatore proprio l'evidenza Q(o | a): la quantità che abbiamo appena visto essere intrattabile. In altre parole, per minimizzare questa KL dovremmo già conoscere il posterior, che è proprio ciò che stiamo cercando di approssimare.

Serve allora una quantità che si possa calcolare senza conoscere l'evidenza, ma che sia legata a questa divergenza in modo da poterla minimizzare indirettamente: la **Variational Free Energy (VFE)**.

---

# 1.4 Variational Free Energy (VFE)

La **Variational Free Energy (VFE)** è la quantità che permette di aggirare il problema dell'evidenza. È una funzione della credenza q(sₜ): dato un modello generativo e un'osservazione, restituisce un numero che dice **quanto bene quella credenza spiega ciò che l'agente ha osservato**. Più la VFE è bassa, migliore è la credenza.

La sua caratteristica fondamentale è che, a differenza della KL vista sopra, **si può calcolare**. Per farlo non serve né il posterior vero né l'evidenza: basta la distribuzione congiunta Q(o, sₜ | a), cioè il prodotto likelihood × prior predittivo, che il modello generativo fornisce direttamente. La definizione è:

$$F = \mathbb{E}_q\big[\ln q(s_t) - \ln Q(o, s_t \mid a)\big]$$

Dove la media $\mathbb{E}_q$ è fatta rispetto alla credenza q, cioè ogni stato pesa in base a quanto l'agente ci crede. Dentro la media compaiono solo due cose:

- **q(sₜ)**: la credenza dell'agente, che conosciamo perché l'abbiamo scelta noi;
- **Q(o, sₜ | a)**: il modello generativo valutato sull'osservazione reale, che conosciamo perché è il modello dell'agente.

Questa è una quantità da **minimizzare**: a ogni istante l'agente aggiorna la propria credenza q in modo da rendere la VFE il più bassa possibile.

Ma perché proprio questa quantità? A prima vista la definizione non sembra avere nulla a che fare con la KL che volevamo minimizzare. Il collegamento diventa evidente riscrivendo la VFE in una forma equivalente, come vediamo di seguito.
Con qualche passaggio algebrico si ottiene:

$$F = \underbrace{D_{KL}\big[q(s_t)\ \Vert\ Q(s_t \mid o, a)\big]}_{\text{errore di approssimazione} \ \geq\ 0}\ \underbrace{-\ \ln Q(o \mid a)}_{\text{sorpresa}}$$

> [!NOTE]
> **Da dove viene questa forma.** Partiamo dalla definizione della VFE:
> 
> $$F = \mathbb{E}_q\big[\ln q(s_t) - \ln Q(o, s_t \mid a)\big]$$
> 
> Per la regola del prodotto, la congiunta si può scrivere partendo dall'osservazione:
> 
> $$Q(o, s_t \mid a) = Q(s_t \mid o, a) \cdot Q(o \mid a)$$
>
> Prendendo il logaritmo, il prodotto diventa una somma:
>
> $$\ln Q(o, s_t \mid a) = \ln Q(s_t \mid o, a) + \ln Q(o \mid a)$$
>
> e sostituiamo $\ln Q(o, s_t \mid a)$ con la sua scomposizione $\ln Q(s_t \mid o, a) + \ln Q(o \mid a)$:
>
> $$F = \mathbb{E}_q\big[\ln q(s_t) - \big(\ln Q(s_t \mid o, a) + \ln Q(o \mid a)\big)\big] = \mathbb{E}_q\big[\ln q(s_t) - \ln Q(s_t \mid o, a) - \ln Q(o \mid a)\big]$$
>
> Sostituendo nella definizione della VFE:
>
> $$F = \mathbb{E}_q\big[\ln q(s_t) - \ln Q(s_t \mid o, a) - \ln Q(o \mid a)\big]$$
>
> L'ultimo termine, $\ln Q(o \mid a)$, non dipende dallo stato, quindi la media non lo cambia e può uscire dalla parentesi. Quello che resta dentro è esattamente la KL tra la credenza e il posterior vero.

Questa forma ci dice due cose importanti.

**1. Minimizzare la VFE avvicina la credenza al posterior vero.** Una volta arrivata l'osservazione, la sorpresa $-\ln Q(o \mid a)$ è un numero fisso: dipende dall'osservazione e dal modello, ma **non dalla credenza q**. Quando l'agente modifica q per abbassare F, l'unico termine che può scendere è quindi l'errore di approssimazione. Abbassare la VFE equivale ad avvicinare q al posterior vero, e lo si può fare **senza mai calcolare l'evidenza**. Nel caso migliore l'errore si annulla, q coincide con il posterior vero e la VFE è uguale alla sorpresa.

**2. La VFE è un limite superiore della sorpresa.** Poiché l'evidenza Q(o | a) è una probabilità compresa tra 0 e 1, il suo logaritmo è negativo: il segno meno davanti rende quindi la sorpresa $-\ln Q(o \mid a)$ un numero **positivo**, piccolo quando l'osservazione era attesa e grande quando era inaspettata. L'errore di approssimazione è una KL, quindi anch'esso non è mai negativo. Ne segue che la VFE, essendo la somma dei due, è sempre maggiore o uguale alla sorpresa:

$$F \ \geq\ -\ln Q(o \mid a)$$

La VFE fa quindi da "tetto" alla sorpresa: se la VFE è bassa, anche la sorpresa lo è. Nel machine learning la stessa relazione si scrive cambiando segno, $-F \leq \ln Q(o \mid a)$, e la quantità $-F$ prende il nome di **ELBO** (*Evidence Lower Bound*), perché fa da "pavimento" al logaritmo dell'evidenza.

---

### 1.4.1 Due scomposizioni della VFE

La forma vista sopra (errore di approssimazione + sorpresa) serve a capire *perché* minimizzare la VFE funziona, ma non a calcolarla, perché contiene il posterior vero e l'evidenza. Esistono però altri due modi di riscrivere la stessa VFE, che usano solo quantità note e che aiutano a interpretarla. Il valore di F è sempre lo stesso: cambia solo il modo di leggerlo.

#### Complessità – accuratezza

Scomponendo la congiunta partendo dallo stato, $Q(o, s_t \mid a) = Q(s_t \mid a) \cdot Q(o \mid s_t)$, e sostituendo nella definizione si ottiene:

$$F = \underbrace{D_{KL}\big[q(s_t) \ \Vert\ Q(s_t \mid a)\big]}_{\text{complessità}} \ -\ \underbrace{\mathbb{E}_q\big[\ln Q(o \mid s_t)\big]}_{\text{accuratezza}}$$

- **Complessità**: quanto la credenza aggiornata si allontana dal prior predittivo, cioè quanto l'agente **deve cambiare idea** rispetto a ciò che si aspettava prima di osservare;
- **Accuratezza**: quanto gli stati in cui l'agente crede rendono probabile l'osservazione ricevuta. Compare con il segno meno, quindi va **massimizzata**.

Minimizzare la VFE significa quindi **spiegare bene i dati cambiando idea il meno possibile**. È la forma che si usa di solito nel codice, perché richiede solo il prior predittivo e la likelihood.

#### Entropia – consistenza

Per questa scomposizione serve prima un nuovo concetto: l'**entropia** di una distribuzione, che misura quanto è "diffusa":

$$H[q] = -\mathbb{E}_q\big[\ln q(s_t)\big]$$

Il segno meno ha lo stesso ruolo che aveva nella sorpresa: poiché q è una probabilità compresa tra 0 e 1, il suo logaritmo è negativo, e il meno rende l'entropia un numero positivo. L'entropia è alta quando l'agente distribuisce la probabilità su molti stati, bassa quando la concentra su uno solo.

Ora guardiamo la definizione della VFE e separiamo i due termini:

$$F = \mathbb{E}_q\big[\ln q(s_t)\big] - \mathbb{E}_q\big[\ln Q(o, s_t \mid a)\big]$$

Il primo termine è proprio l'entropia senza il segno meno davanti, cioè $\mathbb{E}_q[\ln q(s_t)] = -H[q]$. Sostituendo:

$$F = \underbrace{H[q]}_{-\ \text{entropia}} \-\ \underbrace{\mathbb{E}_q\big[\ln Q(o, s_t \mid a)\big]}_{\text{consistenza}}$$

- **Entropia**: compare con il segno meno, quindi minimizzare F spinge ad **aumentare l'entropia**, cioè a **non sbilanciarsi più del necessario** e a non dare per certo ciò che i dati non dicono.
- **Consistenza**: quanto gli stati in cui l'agente crede sono compatibili con il modello generativo e con l'osservazione ricevuta. Anche questa compare con il segno meno, quindi va **massimizzata**: spinge la credenza a **concentrarsi sugli stati che spiegano bene i dati**.

Le due spinte sono in tensione: l'entropia vuole una credenza aperta, la consistenza la vuole concentrata. Il minimo della VFE è il punto di equilibrio tra le due.

---

### 1.4.2 VFE passo per passo

La VFE non richiede di considerare tutta la storia. Grazie alla fattorizzazione markoviana, la VFE di una sequenza è la somma delle VFE dei singoli istanti, quindi si può calcolare e minimizzare a ogni step:

$$F_t = D_{KL}\big[q(s_t) \;\Vert\; Q(s_t \mid a_{t-1})\big] - \mathbb{E}_q\big[\ln Q(o_t \mid s_t)\big]$$

Questo è anche ciò che rende possibile il passo successivo: se la VFE si può valutare in un singolo istante, si può valutare anche in istanti futuri e ipotetici.

---

### 1.5 Expected Free Energy (EFE)

Finora l'agente ha usato la VFE in modo **retrospettivo**: arriva un'osservazione e l'agente aggiorna la credenza per spiegarla nel modo migliore. Ma un agente non si limita a osservare passivamente: con le sue azioni può influenzare quali osservazioni riceverà in futuro. Questo apre una domanda nuova: *quale azione conviene compiere adesso?*

L'idea dell'Active Inference è usare lo stesso strumento anche in avanti: scegliere le azioni che porteranno a una free energy bassa **nel futuro**. Il problema è che le osservazioni future non sono ancora arrivate, quindi la VFE non si può calcolare direttamente. L'agente può però usare il suo modello generativo per **prevedere** quali stati e osservazioni seguiranno a ciascuna azione e calcolare la VFE **in media** su tutte queste possibilità. Questa VFE futura e attesa si chiama **Expected Free Energy (EFE)** e si indica con G.

Per un'azione (o una sequenza di azioni) a, l'EFE è:

$$G(a) \approx \mathbb{E}_{Q(o, s \mid a)}\big[\ln q(s \mid a) - \ln Q(o, s \mid a)\big]$$

Il simbolo ≈ indica che questa non è ancora la forma definitiva: è il punto di partenza, che verrà completato introducendo le preferenze dell'agente.

In sintesi, VFE ed EFE hanno la stessa struttura ma ruoli diversi nel ciclo, come riassunto nella [Tabella 1.1](#tabella-11):

| | VFE | EFE |
|---|---|---|
| guarda | il passato (osservazione già ricevuta) | il futuro (osservazioni previste) |
| osservazione | fissa, quella reale | incerta, quindi si fa una media su tutte quelle possibili |
| serve a | aggiornare la credenza (passo 2 del ciclo) | scegliere l'azione (passo 3 del ciclo) |

*Tabella 1.1 – Confronto tra Variational Free Energy ed Expected Free Energy*

---

### 1.5.1 Le preferenze: P(o | C)

La formula precedente da sola non basta: un agente che minimizza solo quella cercherebbe di rendere il futuro *prevedibile*, ma non avrebbe nessun obiettivo. Serve qualcosa che dica **quali osservazioni sono desiderabili**.

È qui che entra la distribuzione P(o | C) introdotta nella sezione [sezione 1.2](#12-processo-generativo-e-modello-generativo). Per sopravvivere, un agente deve restare in un insieme di stati "vitali": un organismo deve mantenere la temperatura corporea vicina ai 37 °C, un pesce deve stare nell'acqua. P(o | C) descrive proprio le osservazioni compatibili con questa condizione: è alta per le osservazioni che l'agente vuole ricevere e bassa per quelle da evitare.

A differenza del reinforcement learning, dove l'obiettivo si definisce con ricompense progettate a mano, in Active Inference l'obiettivo si codifica come **le osservazioni che l'agente si aspetta di ricevere se sta funzionando bene**. L'agente agisce per rendere vere queste aspettative, cioè per raccogliere evidenza a favore del proprio "essere in vita". Per questo si parla di **auto-evidenziazione** (*self-evidencing*).

---

### 1.5.2 La forma finale dell'EFE

Inserendo le preferenze nella formula si arriva alla forma con cui l'EFE viene usata nella pratica:

$$G(a) = -\underbrace{\mathbb{E}_{Q(o \mid a)}\Big[D_{KL}\big[Q(s \mid o, a) \ \Vert\ q(s \mid a)\big]\Big]}_{\text{valore epistemico}} \ -\; \underbrace{\mathbb{E}_{Q(o \mid a)}\big[\ln P(o \mid C)\big]}_{\text{valore pragmatico}}$$

> [!NOTE]
> **Da dove viene questa forma.** Si parte dalla definizione e si scompone la congiunta partendo dall'osservazione, come per la VFE: $Q(o, s \mid a) = Q(s \mid o, a) \cdot Q(o \mid a)$. Prendendo il logaritmo e sostituendo:
>
> $$G(a) = \mathbb{E}_{Q(o, s \mid a)}\big[\ln q(s \mid a) - \ln Q(s \mid o, a)\big] - \mathbb{E}_{Q(o \mid a)}\big[\ln Q(o \mid a)\big]$$
>
> A questo punto si fa la scelta chiave dell'Active Inference: nell'ultimo termine, le osservazioni *previste* $Q(o \mid a)$ vengono sostituite con le osservazioni *desiderate* $P(o \mid C)$. In questo modo l'agente non valuta solo quanto le osservazioni future sono probabili, ma quanto sono **compatibili con le sue preferenze**.
>
> Il primo termine, invece, è una KL con le due distribuzioni scambiate e il segno cambiato. Siccome $\ln q - \ln Q = -(\ln Q - \ln q)$, si ottiene:
>
> $$\mathbb{E}_{Q(o, s \mid a)}\big[\ln q(s \mid a) - \ln Q(s \mid o, a)\big] = -\ \mathbb{E}_{Q(o \mid a)}\Big[D_{KL}\big[Q(s \mid o, a) \ \Vert\  q(s \mid a)\big]\Big]$$
>
> Mettendo insieme i due pezzi si arriva alla forma finale.

I due termini hanno un significato preciso.

- **Valore epistemico (information gain)**: confronta la credenza *prima* di osservare, $q(s \mid a)$, con quella *dopo* aver osservato, $Q(s \mid o, a)$, e fa la media su tutte le osservazioni che l'azione potrebbe produrre. Misura quanto l'agente si aspetta di **cambiare idea**, cioè quanta informazione guadagnerà. È alto per le azioni che riducono l'incertezza;
- **Valore pragmatico**: misura quanto le osservazioni che l'azione produrrà sono **compatibili con le preferenze** P(o | C). È alto per le azioni che portano l'agente verso gli stati desiderati.

Entrambi i termini hanno il segno meno davanti, quindi **minimizzare l'EFE significa massimizzare insieme informazione e raggiungimento degli obiettivi**.

---

### 1.5.3 Esplorazione e sfruttamento

Il vantaggio principale dell'EFE è che il bilanciamento tra **esplorare** (raccogliere informazione) e **sfruttare** (agire verso l'obiettivo) non va progettato a mano: nasce dalla formula, in base allo stato della credenza.

Per esempio, un agente che monitora un sistema può scegliere tra tre azioni: non fare nulla, attivare un sensore aggiuntivo o intervenire per correggere un'anomalia.

| situazione | valore epistemico | valore pragmatico | azione scelta |
|---|---|---|---|
| l'agente è sicuro che tutto è normale | basso per tutte le azioni | già alto senza fare nulla | **non fare nulla** |
| l'agente è incerto: normale o anomalo? | alto per il sensore aggiuntivo | simile per tutte le azioni | **attivare il sensore** |
| l'agente è sicuro che c'è un'anomalia | basso (non c'è più nulla da scoprire) | alto per l'intervento correttivo | **intervenire** |

Lo stesso criterio produce comportamenti diversi a seconda di quanto l'agente sa: quando è incerto si informa, quando è sicuro agisce. Una regola a soglie fissa, come quella vista nella sezione [sezione 1.1](#11-Perché-non-bastano-le-regole-fisse), non può farlo: decide guardando solo il valore dell'osservazione e, non avendo una credenza, non sa distinguere quando le conviene raccogliere informazione e quando invece intervenire.

---

### 1.6 Dall'EFE all'azione

Alla fine del passo 3 l'agente ha valutato tutte le azioni candidate: per ciascuna ha calcolato un valore G(a), che riassume in un solo numero quanta informazione l'azione porterebbe (valore epistemico) e quanto avvicinerebbe l'agente ai suoi obiettivi (valore pragmatico). Più G(a) è bassa, più l'azione è conveniente.

Resta l'ultimo passo del ciclo: passare da questi numeri a **una scelta concreta**, cioè decidere quale azione eseguire. A prima vista basterebbe prendere l'azione con la G più bassa. Nella pratica però conviene passare da un passaggio intermedio: trasformare i valori G(a) in **probabilità sulle azioni**. In questo modo l'agente non sa solo quale azione è la migliore, ma anche *di quanto* è migliore delle altre, e si può regolare quanto la scelta debba essere decisa o lasciare spazio alle alternative.

La sezione è organizzata in quattro passaggi:

- [sezione 1.6.1](#161-dall-efe-allazione): Come trasformare i valori G(a) in probabilità, tramite la funzione softmax;
- [sezione 1.6.2](#162-Il-ruolo-della-precisione-γ): Come la precisione γ regola quanto la scelta è decisa;
- [sezione 1.6.3](#163-La-scelta-dell-azione): Come si sceglie l'azione a partire dalle probabilità;
- [sezione 1.6.4](#164-Chiusura-del-ciclo): Come l'azione eseguita chiude il ciclo e prepara l'istante successivo.

---

### 1.6.1 Dai valori G(a) alle probabilità: la softmax

Questi valori però non sono probabilità: possono essere positivi o negativi, non sommano a 1 e non dicono *quanto* un'azione è preferibile alle altre. Serve una funzione che li trasformi in una **distribuzione di probabilità sulle azioni**, rispettando tre requisiti:

1. le azioni con G **più basso** devono ricevere probabilità **più alta**, perché l'EFE va minimizzata;
2. tutte le probabilità devono essere **positive**;
3. devono **sommare a 1**.

La funzione che li soddisfa si chiama **softmax**. Costruiamola un passo alla volta, seguendo un esempio con tre azioni: non fare nulla (G = 2.0), attivare il sensore (G = 1.5) e intervenire (G = 3.0).

**Passo 1: cambiare segno.** Prendendo −G(a), l'ordine si inverte: l'azione migliore diventa quella con il valore più *alto* ossia -1.5.

| azione | G(a) | −G(a) |
|---|---|---|
| non fare nulla | 2.0 | −2.0 |
| attivare il sensore | 1.5 | **−1.5** |
| intervenire | 3.0 | −3.0 |

**Passo 2: applicare l'esponenziale.** I valori sono ancora negativi, quindi non possono essere probabilità. L'esponenziale $e^{x}$ li rende tutti positivi **senza cambiarne l'ordine**: il valore più alto resta il più alto.

| azione | −G(a) | $e^{-G(a)}$ |
|---|---|---|
| non fare nulla | −2.0 | 0.135 |
| attivare il sensore | −1.5 | **0.223** |
| intervenire | −3.0 | 0.050 |

**Passo 3: normalizzare.** I valori sono positivi ma sommano a 0.408 (0.135 + 0.223 + 0.050 = 0.408 la somma della colonna $e^{-G(a)}$), non a 1. Dividendo ciascuno per la somma si ottengono probabilità vere. È lo stesso principio della normalizzazione vista con l'evidenza nella [sezione 1.3](#13-inferenza-dalla-likelihood-alla-credenza).

| azione | $e^{-G(a)}$ | P(a) |
|---|---|---|
| non fare nulla | 0.135 | 0.135 / 0.408 = 0.33 |
| attivare il sensore | 0.223 | 0.223 / 0.408 = **0.55** |
| intervenire | 0.050 | 0.050 / 0.408 = 0.12 |

**Passo 4: aggiungere la precisione γ.** Infine si moltiplica G(a) per un parametro γ, che regola quanto la scelta è decisa ([sezione 1.6.2](#162-Il-ruolo-della-precisione-γ)). Mettendo insieme i quattro passi si ottiene la formula completa:

$$P(a) = \sigma\big(-\gamma\ G(a)\big) = \frac{e^{-\gamma\ G(a)}}{\sum_{a'} e^{-\gamma\ G(a')}}$$

Da notare che:

- Il numeratore applica i passi 1, 2 e 4 all'azione a. Il denominatore somma lo stesso valore su tutte le azioni possibili (passo 3);
  
- L'apice serve a distinguere due ruoli diversi della lettera "a" dove: nel numeratore, a è l'azione specifica di cui stai calcolando la probabilità mentre nel denominatore, a′ è una variabile che scorre su tutte le azioni possibili, una dopo l'altra, per sommarle.

> [!NOTE]
> **Perché proprio l'esponenziale?** Per rendere i valori positivi si potrebbero usare anche altre funzioni, ma l'esponenziale ha una proprietà comoda: il rapporto tra le probabilità di due azioni dipende solo dalla **differenza** tra le loro EFE,
>
> $$\frac{P(a_1)}{P(a_2)} = e^{-\gamma\ (G(a_1) - G(a_2))}$$
>
> Conta quindi solo quanto un'azione è migliore dell'altra, non il valore assoluto di G. Inoltre, piccole differenze di EFE producono differenze di probabilità moderate, mentre differenze grandi le amplificano molto. Il nome *softmax* viene proprio da qui: è una versione "morbida" del massimo, che invece di scegliere solo il migliore assegna a ogni azione una probabilità tanto più alta quanto più bassa è la sua EFE.

---

### 1.6.2 Il ruolo della precisione γ

Il parametro **γ (precisione)** controlla quanto l'agente è "deciso" nella scelta. Per capire come, ricordiamo dalla sezione [sezione 1.6.1](#161-dall-efe-allazione) che il rapporto tra le probabilità di due azioni dipende dalla differenza tra le loro EFE, **moltiplicata per γ**:

$$\frac{P(a_1)}{P(a_2)} = e^{-\gamma\ (G(a_1) - G(a_2))}$$

γ agisce quindi come una "lente" sulle differenze tra le azioni. Nell'esempio, attivare il sensore ha un'EFE più bassa di 0.5 rispetto a non fare nulla:

- Con **γ = 0.1** la differenza diventa 0.1 × 0.5 = 0.05, quindi il sensore è preferito solo di $e^{0.05} \approx 1.05$ volte: quasi niente;
- Con **γ = 5** la differenza diventa 5 × 0.5 = 2.5, quindi il sensore è preferito di $e^{2.5} \approx 12$ volte.

Riprendendo l'esempio della sezione precedente, le probabilità delle tre azioni cambiano così:

| azione | G(a) | γ = 0.1 | γ = 1 | γ = 5 |
|---|---|---|---|---|
| non fare nulla | 2.0 | 0.34 | 0.33 | 0.08 |
| attivare il sensore | 1.5 | 0.36 | 0.55 | **0.92** |
| intervenire | 3.0 | 0.31 | 0.12 | 0.00 |

*Tabella 1.2 – Effetto della precisione γ sulla distribuzione delle azioni*

- Con **γ basso** le differenze tra le EFE vengono "schiacciate" e le probabilità diventano quasi uguali: l'agente è indeciso e sceglierebbe quasi a caso;
- Con **γ alto** le differenze vengono amplificate e quasi tutta la probabilità va sull'azione migliore: l'agente è sicuro della sua scelta.

Nei due casi estremi:

- Per **γ → 0** tutte le azioni hanno la stessa probabilità, cioè la scelta è completamente casuale;
- Per **γ → ∞** tutta la probabilità va sull'azione con EFE minima, cioè la scelta coincide con l'**argmin** di G.

Il nome "precisione" si può leggere anche così: γ esprime **quanto l'agente si fida delle proprie stime di EFE**. Se il modello è affidabile ha senso un γ alto e si segue la stima; se è ancora impreciso, ad esempio all'inizio dell'apprendimento, un γ più basso lascia spazio anche ad azioni che sembrano peggiori. 
  
---

### 1.6.3 La scelta dell'azione

A questo punto l'agente ha una probabilità P(a) per ogni azione. Resta da decidere quale eseguire, e ci sono due modi per farlo.

#### Scelta deterministica

Il modo più semplice è prendere sempre l'azione con la **probabilità più alta**:

$$a_t = \arg\max_a P(a) = \arg\min_a G(a)$$

La notazione $\arg\max_a P(a)$ si legge "l'azione a che rende P(a) massima". Non indica il valore massimo della probabilità, ma **quale azione** lo raggiunge. Siccome la softmax assegna la probabilità più alta all'azione con l'EFE più bassa, scegliere la più probabile equivale a scegliere quella con **EFE minima**, cioè $\arg\min_a G(a)$.

Nell'esempio, con le probabilità 0.33, 0.55 e 0.12, l'agente sceglie **sempre** di attivare il sensore, qualunque sia il valore di γ: γ cambia le probabilità, ma non quale azione è la più probabile.

- **Vantaggi**: è semplice e **riproducibile**. A parità di situazione l'agente fa sempre la stessa scelta, e questo rende il comportamento facile da analizzare e confrontare tra metodi diversi.
- **Svantaggi**: l'agente non prova mai le alternative. Se le sue stime di EFE sono sbagliate, ad esempio perché il modello è ancora impreciso, continuerà a ripetere la stessa scelta senza accorgersene.

#### Scelta stocastica

In alternativa, l'azione si può **estrarre a caso** secondo le probabilità P(a), come lanciando un dado "truccato" in cui ogni faccia ha una probabilità diversa di uscire. Nell'esempio con γ = 1:

- nel 55% dei casi l'agente attiva il sensore;
- nel 33% dei casi non fa nulla;
- nel 12% dei casi interviene.

L'azione migliore resta la più frequente, ma anche le altre hanno qualche possibilità di essere scelte. **Quanto spesso** succede dipende da γ: con γ = 5 il sensore verrebbe scelto nel 92% dei casi e le alternative quasi mai.

- **Vantaggi**: l'agente ogni tanto prova azioni diverse, e questo può aiutarlo a scoprire che le sue stime erano sbagliate.
- **Svantaggi**: il comportamento è meno prevedibile. Due esecuzioni nella stessa situazione possono dare scelte diverse, e questo rende più difficile analizzare i risultati.

#### Il legame tra le due scelte

Le due modalità sembrano diverse, ma in realtà la scelta deterministica è un **caso particolare** di quella stocastica. Per vederlo, immaginiamo di usare la scelta stocastica e di aumentare γ sempre di più, riprendendo l'esempio della [Tabella 1.2](#tabella-12):

| γ | probabilità di scegliere il sensore | cosa succede estraendo a caso |
|---|---|---|
| 1 | 0.55 | il sensore esce poco più di una volta su due |
| 5 | 0.92 | il sensore esce quasi sempre |
| 20 | ≈ 1.00 | le alternative non escono praticamente mai |
| → ∞ | 1 | esce **sempre** il sensore |

Più γ cresce, più il "dado truccato" diventa sbilanciato verso l'azione migliore. Al limite, quando γ diventa infinitamente grande, l'azione con EFE minima ha probabilità 1 e tutte le altre probabilità 0: il dado ha in pratica **una sola faccia**. Estrarre a caso dà quindi sempre la stessa azione, cioè esattamente quella che sceglierebbe l'argmax.

In altre parole, scegliere in modo deterministico equivale a usare la scelta stocastica con una precisione infinita. γ permette quindi di passare con continuità da un agente che sceglie quasi a caso (γ basso) a uno che sceglie sempre l'azione migliore (γ molto alto).

> [!TIP]
> **Prova tu.** Nella [versione interattiva](https://sookyura.github.io/Un-tutorial-in-quattro-implementazioni/capitolo1-softmax.html) puoi cambiare l'EFE delle azioni e la precisione γ, vedere passo per passo come la softmax calcola le probabilità e simulare 100 scelte deterministiche e stocastiche.

[![Grafico interattivo della softmax](./Image/anteprima_capitolo1.png)](https://sookyura.github.io/Un-tutorial-in-quattro-implementazioni/capitolo1-softmax.html)


---

### 1.6.4 Chiusura del ciclo

L'azione scelta viene eseguita e modifica il mondo. Può farlo in due modi diversi, che corrispondono a due pezzi diversi del modello generativo:

- **Azioni che cambiano lo stato**, come un intervento correttivo: modificano il modo in cui il mondo evolve, quindi agiscono sul **modello di transizione** Q(sₜ₊₁ | sₜ, aₜ);
- **Azioni che cambiano le osservazioni**, come l'attivazione di un sensore: non modificano lo stato del mondo, ma cambiano quali informazioni l'agente riceverà, quindi agiscono sulla **likelihood** Q(oₜ | sₜ).

Le prime sono le azioni che portano verso gli obiettivi (valore pragmatico), le seconde quelle che servono a raccogliere informazione (valore epistemico).

Dopo l'azione, il mondo produce una nuova osservazione e il ciclo della [Figura 1.1](#figura-11) ricomincia dal passo 1. L'azione appena eseguita però non viene dimenticata: all'istante successivo entra nel **prior predittivo** ([sezione 1.3](#13-inferenza-dalla-likelihood-alla-credenza)), perché l'agente la usa con il modello di transizione per prevedere dove si trova il mondo *prima* di guardare la nuova osservazione.

#### Un giro completo del ciclo

Per vedere come i pezzi del capitolo lavorano insieme, seguiamo l'agente per alcuni istanti:

1. **Istante t.** Arriva un'osservazione ambigua, compatibile sia con lo stato normale sia con quello anomalo. L'inferenza produce una credenza incerta, ad esempio 50% e 50%. Calcolando l'EFE, attivare il sensore ha un valore epistemico alto, perché potrebbe chiarire la situazione: è l'azione con G più bassa e viene scelta.
2. **Istante t+1.** Il sensore fornisce un'informazione in più. La nuova osservazione indica chiaramente un'anomalia e la credenza si sposta, ad esempio al 90% su "anomalo". Ora il valore epistemico è basso, perché non c'è più molto da scoprire, mentre il valore pragmatico dell'intervento è alto: l'agente sceglie di intervenire.
3. **Istante t+2.** L'intervento riporta il sistema allo stato normale. Le osservazioni tornano compatibili con le preferenze P(o | C), la credenza si concentra su "normale" e l'azione migliore torna a essere non fare nulla.

In tre giri del ciclo l'agente si è prima informato, poi ha agito e infine è tornato a una condizione stabile, **senza nessuna regola scritta a mano**: tutto è emerso dalla minimizzazione della VFE (per aggiornare le credenze) e dell'EFE (per scegliere le azioni).

---

### 1.7 Dove intervengono i quattro metodi

Il ciclo descritto in questo capitolo è comune a tutti gli agenti di Active Inference. I quattro metodi presentati nei capitoli successivi non lo cambiano nella struttura: ciascuno modifica **uno solo dei passi**, scegliendo un modo diverso di calcolare una delle quantità introdotte finora. La [Tabella 1.3](#tabella-13) riassume quale passo modifica ciascun metodo.

<a id="tabella-13"></a>

| Passo del ciclo | Cosa si calcola | Metodi che lo modificano |
|---|---|---|
| **Inferenza** (passo 2) | la credenza q(sₜ) | **Inferenza esplicita**: aggiornamento bayesiano (sezione 1.3)<br>**PosteriorNet**: inferenza ammortizzata con una rete neurale |
| **EFE, parte pragmatica** (passo 3) | il valore pragmatico | **Omeostatico**: preferenze fisse definite a priori<br>**Estrinseco**: valore appreso dall'esperienza con TD Learning |

*Tabella 1.3 – Passi del ciclo modificati dai quattro metodi*

Il resto del ciclo, cioè l'osservazione, il valore epistemico e la selezione dell'azione tramite softmax, resta invariato in tutti i metodi. Così ogni capitolo successivo può concentrarsi solo sulla parte che cambia, e il confronto tra i metodi mette in evidenza l'effetto di quella singola scelta.

I metodi sono presentati in ordine di difficoltà di implementazione crescente:

---

> [!TIP]
> **Per approfondire.** Questo capitolo non ha la pretesa di essere una trattazione completa dell'Active Inference. L'obiettivo è stato rendere i concetti principali il più chiari e accessibili possibile, anche a chi li incontra per la prima volta, concentrandosi solo su ciò che serve per seguire le implementazioni dei capitoli successivi. Per questo motivo alcuni passaggi sono stati semplificati e alcuni argomenti, come le interpretazioni della probabilità, i processi decisionali di Markov (MDP e POMDP), il Markov blanket e la derivazione completa dell'Expected Free Energy, sono stati solo accennati o lasciati fuori.
>
> Per una visione più rigorosa e completa, con tutti i passaggi matematici in dettaglio, si consiglia la lettura del tutorial sull'Active Inference da cui questo capitolo prende spunto, disponibile in tre lingue:
>
> - ES [Español](https://github.com/QwertyJacob/deep_active_inference_tutorial/blob/main/esp_undergrad.ipynb)
> - IT [Italiano](https://colab.research.google.com/drive/1XM32URyTvesfIjQ2EZPCR0KnzjAAzlul#scrollTo=4f4fb729)
> - GB [English](https://colab.research.google.com/github/QwertyJacob/deep_active_inference_tutorial/blob/main/main.ipynb#scrollTo=c734f41)


