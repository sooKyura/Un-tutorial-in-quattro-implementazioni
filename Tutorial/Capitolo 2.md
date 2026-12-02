# EFE con valore pragmatico omeostatico
In questo capitolo vedremo questo primo metodo che è anche il più semplice da implementare. Rispetto al ciclo descritto nel [Capitolo 1 – Figura 1.1](./Capitolo%201.md#figura-11) modifica un solo punto: il modo in cui si calcola il valore pragmatico dell'EFE (passo 3). Le preferenze dell'agente sono fisse e definite a priori: l'agente sa fin dall'inizio quale valore vuole osservare e misura quanto ogni azione lo avvicina a quel valore. Non c'è nessuna fase di apprendimento e nessun parametro da addestrare.

---

# 2.1 L'idea: l'omeostasi

Il termine **omeostasi** viene dalla biologia e indica la capacità di un organismo di mantenere stabili alcune grandezze interne, nonostante i cambiamenti dell'ambiente esterno. Alcuni esempi:

- Il corpo umano mantiene la temperatura vicina ai **37 °C**: se fa caldo suda, se fa freddo trema;
- La concentrazione di zucchero nel sangue resta in un intervallo ristretto grazie all'insulina e al glucagone;
- La pressione sanguigna viene regolata continuamente dal sistema nervoso.

In tutti questi casi compaiono sempre tre elementi:

1. Un **valore di riferimento** (*set point*), cioè il valore "giusto" della grandezza;
2. Una **deviazione**, cioè quanto la grandezza si è allontanata dal riferimento;
3. Un'**azione correttiva**, che riporta la grandezza verso il riferimento.

L'organismo non ha bisogno di imparare che 37 °C è la temperatura giusta: è un'informazione già "scritta" nel suo funzionamento. Il suo compito è solo accorgersi delle deviazioni e correggerle.

Questa idea si collega direttamente all'Active Inference. Nella [sezione 1.5](./Capitolo%201.md#15-expected-free-energy-efe) abbiamo visto che le preferenze dell'agente sono descritte dalla distribuzione P(o | C), cioè dalle osservazioni che l'agente deve ricevere per "restare in vita". L'omeostasi ne è il caso più semplice: le osservazioni preferite sono quelle **vicine al valore di riferimento**, e diventano sempre meno desiderabili man mano che ci si allontana.

L'approccio omeostatico traduce questa idea nel modo più diretto possibile:

- Il valore di riferimento diventa un **target** $T^*$, noto all'agente fin dall'inizio;
- Per ogni azione l'agente prevede dove si troverà la grandezza controllata e valuta quanto la previsione è **vicina al target**: più è vicina, migliore è l'azione;
- La distanza dal target si misura con un **costo quadratico**, per cui essere lontani il doppio costa quattro volte tanto.

Le preferenze sono quindi **fisse**: vengono definite una volta da chi progetta l'agente e non cambiano durante l'esecuzione. Come l'organismo con i suoi 37 °C, l'agente non deve imparare cosa vuole, perché lo sa già.

---

## 2.1.1 Perché un costo quadratico

Per decidere quale azione è migliore, l'agente deve misurare **quanto ogni azione lo allontana dal target**. Costruiamo questa misura un passo alla volta.

**Passo 1: la previsione.** Per ogni azione candidata a, l'agente usa il suo modello generativo per prevedere quale valore avrà la grandezza controllata dopo l'azione. Nel caso del termostato, è la temperatura prevista, che indichiamo con $\hat{T}(a)$ (il "cappello" indica che è una stima, non il valore reale).

**Passo 2: la distanza dal target.** Il modo più semplice di confrontare la previsione con il target $T^*$ è farne la differenza:

$$\hat{T}(a) - T^*$$

Questa differenza però ha un segno: è positiva se la temperatura prevista è sopra il target, negativa se è sotto. Un errore di +2 °C e uno di −2 °C sono ugualmente sbagliati, ma come numeri sono diversi.

**Passo 3: il quadrato.** Elevando al quadrato la differenza, il segno sparisce e si ottiene il **costo pragmatico**: 

$$C_{\text{prag}}(a) = \big(\hat{T}(a) - T^*\big)^2$$

Il costo è sempre positivo o nullo, vale zero solo quando la previsione coincide con il target e cresce man mano che ci si allontana. L'agente preferisce le azioni con costo più basso.

Il quadrato non serve solo a togliere il segno. Ha tre proprietà utili:

- **Le piccole deviazioni costano poco, quelle grandi molto.** Un errore di 1 °C costa 1, uno di 2 °C costa 4, uno di 4 °C costa 16. L'agente tollera piccole oscillazioni attorno al target, ma reagisce con decisione quando la grandezza si allontana troppo;
- **È simmetrico.** Un grado sopra e un grado sotto il target costano allo stesso modo;
- **Corrisponde a preferenze gaussiane**, come mostrato nel riquadro qui sotto.

| Distanza dal target | Costo quadratico |
|---|---|
| 0 °C | 0 |
| 0.5 °C | 0.25 |
| 1 °C | 1 |
| 2 °C | 4 |
| 4 °C | 16 |

*Tabella 2.1 – Come cresce il costo quadratico con la distanza dal target*

> [!NOTE]
> **Il legame con P(o | C).** Nella [sezione 1.5](./Capitolo%201.md#15-expected-free-energy-efe) il valore pragmatico è definito come $\mathbb{E}\big[\ln P(o \mid C)\big]$. Il costo quadratico non è una scelta esterna all'Active Inference: è ciò che si ottiene scegliendo per le preferenze una **gaussiana centrata sul target**, con tolleranza $\sigma_C$:
>
> $$P(o \mid C) = \mathcal{N}(o ;\ T^*, \sigma_C^2)$$
>
> Il logaritmo di una gaussiana è un termine quadratico più una costante:
>
> $$\ln P(o \mid C) = -\frac{(o - T^*)^2}{2\sigma_C^2} + \text{costante}$$
>
> Valutandolo nella temperatura prevista $\hat{T}(a)$, la costante e il fattore $\frac{1}{2\sigma_C^2}$ sono uguali per tutte le azioni e non cambiano quale sia la migliore, quindi si possono trascurare. Quello che resta è proprio $-\big(\hat{T}(a) - T^*\big)^2$, cioè il costo quadratico cambiato di segno. Massimizzare il valore pragmatico equivale quindi a minimizzare il costo quadratico.

---

## 2.1.2 Cosa distingue questo approccio

Il metodo omeostatico si basa su un'ipotesi forte: **chi progetta l'agente sa esattamente cosa l'agente deve ottenere**, e può scriverlo come una distanza da un valore fisso. Quando questa ipotesi è vera, il metodo è difficile da battere: è semplice, funziona dal primo istante e il suo comportamento è facile da interpretare.

Quando invece l'obiettivo è più complesso, ad esempio se essere troppo caldi è molto peggio che essere troppo freddi, o se il target non è noto in anticipo, una formula fissa non basta più. È il limite che affronterà il metodo **estrinseco** del Capitolo 4, in cui il valore pragmatico non viene scritto a mano ma **appreso dall'esperienza**.

---

# 2.2 Dove si colloca nel ciclo

Come visto nella [sezione 1.7](./Capitolo%201.md#17-dove-intervengono-i-quattro-metodi), ogni metodo modifica un solo passo del ciclo dell'Active Inference e lascia invariati gli altri. Prima di entrare nei dettagli, vediamo come si realizza ciascun passo in questo metodo, seguendo lo schema della [Figura 1.1](./Capitolo%201.md#figura-11).

**1. Osservazione.** L'agente riceve una misura della grandezza che deve controllare, ad esempio la temperatura letta da un sensore. Come sempre, la misura è affetta da rumore: l'agente non vede il valore reale, ma solo una sua stima imprecisa.

**2. Inferenza.** Per aggiornare la credenza a partire dall'osservazione si usa il **filtro di Kalman**. Non è una scelta specifica del metodo omeostatico, ma la conseguenza del tipo di problema: la temperatura è una grandezza **continua**, quindi la credenza non è una probabilità per ciascuno stato (come nell'esempio normale/anomalo del Capitolo 1) ma una **distribuzione gaussiana**, descritta da una media e da una varianza. In questo caso il filtro di Kalman è il modo più semplice ed efficiente di applicare il teorema di Bayes della [sezione 1.3](./Capitolo%201.md#13-inferenza-dalla-likelihood-alla-credenza). Lo vedremo nella [sezione 2.3.1](#231-Inferenza-con-il-filtro-di-Kalman).

**3. EFE.** Per ogni azione candidata l'agente calcola i due termini dell'EFE:

- il **valore epistemico**, che misura quanto l'azione riduce l'incertezza prevista. Qui si usa una versione semplificata dell'information gain, basata sulla varianza della credenza prevista [sezione 2.4.2](#242-Il-valore-epistemico);
- il **valore pragmatico**, calcolato con il **costo quadratico della distanza dal target** visto nella [sezione 2.1.1](#211-Perché-un-costo-quadratico). È **l'unico elemento che caratterizza questo metodo**: è qui che il metodo omeostatico si distingue da quello estrinseco del Capitolo 4.

**4. Azione.** L'agente sceglie l'azione con EFE minima, come descritto nella [sezione 1.6](./Capitolo%201.md#16-dallefe-allazione), e la esegue: accende o spegne il riscaldamento, oppure decide ogni quanto leggere il sensore.

La Tabella riassume queste scelte:

<a id="tabella-22"></a>

| Passo del ciclo | In questo metodo |
|---|---|
| **1. Osservazione** | una misura rumorosa della grandezza da controllare (es. la temperatura) |
| **2. Inferenza** | credenza gaussiana aggiornata con un filtro di Kalman |
| **3. EFE – epistemico** | quanto l'azione riduce l'incertezza prevista |
| **3. EFE – pragmatico** | **costo quadratico della distanza dal target** ← *ciò che caratterizza il metodo* |
| **4. Azione** | l'azione con EFE minima |

*Tabella 2.2 – Il ciclo dell'Active Inference nel metodo omeostatico*

Questa struttura rende il confronto con gli altri metodi molto diretto. Il metodo estrinseco del Capitolo 4 userà lo **stesso** filtro di Kalman, lo **stesso** valore epistemico e la **stessa** selezione dell'azione, e cambierà **solo** il calcolo del valore pragmatico. Qualunque differenza nel comportamento dei due agenti dipenderà quindi solo da quella scelta.

---

# 2.3 Esempio di riferimento: un termostato intelligente

Per rendere concreto il metodo usiamo come esempio un **termostato intelligente**, che deve mantenere la temperatura di una stanza vicina a un valore desiderato. È l'esempio ideale per il metodo omeostatico, perché l'obiettivo è esattamente quello descritto nella [sezione 2.1](#21-lidea-lomeostasi): mantenere una grandezza vicina a un valore di riferimento.

**Stato nascosto.** È la temperatura reale della stanza insieme alla sua velocità di variazione, $s = [T, \dot{T}]$. Il simbolo $\dot{T}$ (con il punto sopra) indica quanto velocemente la temperatura sta cambiando: se è positivo la stanza si sta scaldando, se è negativo si sta raffreddando. Conoscerlo aiuta l'agente a prevedere dove sarà la temperatura tra qualche istante. L'agente non conosce lo stato esattamente, ma solo attraverso le osservazioni.

**Osservazione.** È la lettura di un sensore di temperatura, affetta da rumore.

**Azioni pragmatiche.** Sono le azioni che contano per questo metodo, perché sono quelle che avvicinano o allontanano la temperatura dal target. Il termostato ne ha due:

- **accendere il riscaldamento**: la temperatura prevista sale, quindi conviene quando la stanza è sotto il target;
- **spegnere il riscaldamento**: la temperatura scende verso quella esterna, quindi conviene quando la stanza è sopra il target o sta per superarlo.

Per ciascuna delle due azioni l'agente prevede la temperatura futura $\hat{T}(a)$ e calcola il costo quadratico $\big(\hat{T}(a) - T^*\big)^2$ . L'azione con costo più basso è quella che porta la stanza più vicino al target. Accendere il riscaldamento ha anche un **costo energetico**: l'agente ha un budget limitato, e se lo esaurisce la simulazione termina. Un buon agente deve quindi scaldare quando serve, senza sprecare energia.

**Azioni epistemiche.** L'agente può anche scegliere ogni quanto leggere il sensore: più spesso quando è incerto, più raramente quando è sicuro. Queste azioni non cambiano la temperatura e quindi non contribuiscono al valore pragmatico. Servono solo a ridurre l'incertezza, e il loro calcolo è lo stesso anche nel metodo estrinseco del Capitolo 4 [sezione 2.4.2](#242-Il-valore-epistemico).

**Target.** È la temperatura desiderata, che cambia con la stagione. Questo mostra che "target fisso" non significa "sempre lo stesso numero": il target può cambiare, purché cambi in modo noto all'agente.

<a id="tabella-24"></a>

| Stagione | Temperatura esterna | Target interno |
|---|---|---|
| Inverno | 0 °C | 20.0 °C |
| Primavera | 15 °C | 21.0 °C |
| Estate | 35 °C | 24.0 °C |
| Autunno | 12 °C | 20.5 °C |

*Tabella 2.3 – Target del termostato nelle diverse stagioni*

A differenza dell'esempio del Capitolo 1, qui lo stato è **continuo**: la temperatura può assumere qualsiasi valore, non solo "normale" o "anomalo". Le idee restano le stesse, cambia solo la forma della credenza: invece di una probabilità per ciascuno stato, l'agente mantiene una **distribuzione gaussiana**, descritta da una **media** (la temperatura più probabile) e da una **varianza** (quanto l'agente è incerto).

---

## 2.3.1 Inferenza con il filtro di Kalman

Quando stati e osservazioni sono gaussiani e le dinamiche sono lineari, il teorema di Bayes della [sezione 1.3](./Capitolo%201.md#13-inferenza-dalla-likelihood-alla-credenza) ha una soluzione esatta in forma chiusa: il **filtro di Kalman**. Il filtro alterna due fasi, che corrispondono esattamente ai due ingredienti di Bayes: il prior predittivo e la correzione con l'osservazione.

**Fase 1: predizione → prior predittivo.** Prima di guardare la nuova osservazione, l'agente fa avanzare la credenza con il modello di transizione, tenendo conto dell'azione compiuta (riscaldamento acceso o spento):

$$\mu^- = A \mu + B u \qquad\qquad \Sigma^- = A \Sigma A^\top + \Sigma_w$$

dove:

- $\mu$ e $\Sigma$ sono la media e la varianza della credenza all'istante precedente;
- $u$ è l'azione compiuta;
- $A$ e $B$ descrivono la dinamica termica, cioè come la temperatura evolve da sola e come cambia per effetto del riscaldamento;
- $\Sigma_w$ è il rumore del processo, cioè quanto il mondo può cambiare in modo imprevisto;
- l'apice $^-$ indica che si tratta della previsione, fatta *prima* di guardare l'osservazione.

Dopo la predizione l'incertezza **aumenta**, perché il mondo può essere cambiato in modo imprevisto.

**Fase 2: aggiornamento → correzione con l'osservazione.** Quando arriva la lettura $o$ del sensore, la credenza viene corretta:

$$K = \frac{\Sigma^- H^\top}{H \Sigma^- H^\top + \sigma_v^2} \qquad \mu = \mu^- + K (o - H \mu^-) \qquad \Sigma = (I - K H) \Sigma^-$$

dove:

- $H$ estrae la temperatura dallo stato, perché il sensore misura solo $T$ e non $\dot{T}$;
- $\sigma_v^2$ è il rumore del sensore;
- $K$ è il **guadagno di Kalman**, che decide quanto fidarsi dell'osservazione rispetto alla predizione. Se il sensore è molto rumoroso, $K$ è piccolo e la credenza cambia poco; se il sensore è preciso, $K$ è grande e la credenza si sposta molto verso l'osservazione.

Dopo l'aggiornamento l'incertezza **diminuisce**, perché l'osservazione ha portato nuova informazione.

> [!NOTE]
> **Kalman e la VFE.** Nel caso gaussiano lineare il filtro di Kalman calcola il posterior **esatto**: la credenza q coincide con il posterior vero, quindi l'errore di approssimazione è zero e la VFE è uguale alla sorpresa. Il termine $o - H \mu^-$ è l'**errore di predizione**, cioè la differenza tra ciò che l'agente si aspettava di osservare e ciò che ha osservato davvero: è proprio la quantità che la minimizzazione della VFE cerca di ridurre.

---

# 2.4 Formule chiave

Nella [sezione 1.5](./Capitolo%201.md#15-expected-free-energy-efe) abbiamo visto che l'EFE di un'azione è composta da due termini:

$$G(a) = -\text{valore epistemico} - \text{valore pragmatico}$$

Per implementare il metodo bisogna quindi decidere **come calcolare concretamente ciascuno dei due termini** nel caso del termostato. Questa sezione li costruisce uno alla volta e poi li mette insieme:

- [sezione 2.4.1](#241-Il-valore-pragmatico), cioè il termine che caratterizza il metodo omeostatico;
- [sezione 2.4.2](#242-Il-valore-epistemico), calcolato a partire dall'incertezza della credenza;
- [sezione 2.4.3](#243-lefe-completa), ottenuta sommando i due termini.

---

## 2.4.1 Il valore pragmatico

Il valore pragmatico è già stato ricavato nella [sezione 2.1.1](#211-perché-un-costo-quadratico): scegliendo per le preferenze una gaussiana centrata sul target, si riduce al **costo quadratico**

$$C_{\text{prag}}(a) = \big(\hat{T}(a) - T^*\big)^2$$

che è il valore pragmatico cambiato di segno: più la temperatura prevista è lontana dal target, più il costo è alto.

> [!NOTE]
> **Perché è un'approssimazione.** La formula esatta del valore pragmatico fa la media del logaritmo su **tutte** le temperature possibili dopo l'azione, non solo su quella più probabile. Per una gaussiana questa media vale $(\hat{T} - T^*)^2 + \sigma^2_{\text{pred}}$, cioè aggiunge anche la varianza prevista. Usare solo la temperatura più probabile $\hat{T}$ è una semplificazione molto comune: ignora quanto la previsione è incerta nella parte pragmatica, ma l'incertezza viene comunque considerata nella parte epistemica.

---

## 2.4.2 Il valore epistemico

Il valore epistemico misura **quanto un'azione aiuta l'agente a ridurre la propria incertezza**. Nella [sezione 1.5](./Capitolo%201.md#15-expected-free-energy-efe) è stato definito come *information gain*, cioè quanto l'agente si aspetta di cambiare idea dopo aver osservato. Calcolarlo esattamente richiede però di considerare tutte le osservazioni possibili e, per ciascuna, la credenza che ne deriverebbe.

Il metodo usa una versione **semplificata**: invece di chiedersi *"quanto cambierò idea?"*, si chiede *"quanto sarò incerto dopo l'azione?"*. L'idea è che un'azione utile per informarsi è quella che lascia l'agente con una credenza più precisa.

Per misurare l'incertezza di una credenza gaussiana si usa la sua **entropia** [sezione 1.4.1](#241-Il-valore-pragmatico), che dipende solo dalla varianza:

$$H = \tfrac{1}{2}\ln\big(2 \pi e \sigma^2\big)$$

Più la varianza è grande, più la gaussiana è "larga" e più l'entropia è alta. Il valore epistemico si definisce come l'**entropia cambiata di segno**, perché meno incertezza significa più valore. Trascurando le costanti $2\pi e$, che sono uguali per tutte le azioni, si ottiene:

$$V_{\text{epist}}(a) = -\tfrac{1}{2}\ln \sigma^2_{\text{pred}}(a)$$

dove $\sigma^2_{\text{pred}}(a)$ è la varianza della temperatura prevista dopo l'azione, calcolata con la fase di predizione del filtro di Kalman [sezione 2.3.1](#231-Inferenza-con-il-filtro-di-Kalman).

**Un esempio.** Se l'agente legge il sensore più spesso, la credenza viene corretta più frequentemente e la varianza prevista resta piccola, quindi il valore epistemico è alto. Se legge il sensore raramente, la varianza cresce tra una lettura e l'altra, quindi il valore epistemico è basso. Quando l'agente è molto incerto, le azioni che riducono la varianza diventano quindi più convenienti.

---

## 2.4.3 L'EFE completa

Ora basta sostituire i due termini nella formula dell'EFE. Facendo attenzione ai segni:

- il valore epistemico ha il **meno** davanti, quindi diventa $-V_{\text{epist}}(a) = +\tfrac{1}{2}\ln \sigma^2_{\text{pred}}(a)$;
- il valore pragmatico ha il **meno** davanti, e siccome il costo quadratico è già il valore pragmatico cambiato di segno, compare con il **più**.

Si ottiene:

$$G(a) = \underbrace{\tfrac{1}{2}\ln \sigma^2_{\text{pred}}(a)}_{\text{incertezza prevista}} + \underbrace{\big(\hat{T}(a) - T^*\big)^2}_{\text{distanza dal target}}$$

L'EFE è quindi la somma di due "costi", e l'agente sceglie l'azione con G più bassa, cioè quella che:

- porta la temperatura **vicino al target** (secondo termine piccolo);
- lascia l'agente **il meno incerto possibile** (primo termine piccolo).

Quando l'agente è sicuro della temperatura, il primo termine è simile per tutte le azioni e la scelta dipende soprattutto dalla distanza dal target. Quando è incerto, le azioni che riducono la varianza guadagnano importanza. È lo stesso bilanciamento tra esplorazione e sfruttamento visto nella [sezione 1.5.3](./Capitolo%201.md#153-esplorazione-e-sfruttamento).

---

# 2.5 Esempio numerico

Prima di passare al codice, applichiamo le formule della [sezione 2.4](#24-formule-chiave) a un caso concreto, facendo i calcoli a mano. Guardiamo i due termini dell'EFE uno alla volta.

## 2.5.1 Il termine pragmatico: regolare la temperatura

Per isolare il termine pragmatico, supponiamo che entrambe le azioni lascino la stessa varianza prevista, $\sigma^2_{\text{pred}} = 1$. Il termine epistemico vale allora $\tfrac{1}{2}\ln 1 = 0$ per tutte e due, e la scelta dipende solo dalla distanza dal target.

**La stanza è fredda.** Siamo in inverno, quindi il target è $T^* = 20$ °C, e la credenza attuale dell'agente è una temperatura di 18.5 °C.

| Azione | Temperatura prevista $\hat{T}$ | Costo pragmatico $(\hat{T} - 20)^2$ | G(a) | P(a) con γ = 1 |
|---|---|---|---|---|
| spegnere | 18.0 °C | 4.00 | 4.00 | 0.02 |
| accendere | 19.5 °C | 0.25 | **0.25** | **0.98** |

*Tabella 2.4 – EFE delle due azioni quando la stanza è sotto il target*

Accendere porta la temperatura molto più vicina al target, quindi ha la G più bassa e quasi tutta la probabilità: l'agente **accende il riscaldamento**.

**La stanza sta per superare il target.** Qualche istante dopo la temperatura è salita a 20.3 °C, e la situazione si ribalta:

| Azione | Temperatura prevista $\hat{T}$ | Costo pragmatico $(\hat{T} - 20)^2$ | G(a) | P(a) con γ = 1 |
|---|---|---|---|---|
| spegnere | 19.8 °C | 0.04 | **0.04** | **0.84** |
| accendere | 21.3 °C | 1.69 | 1.69 | 0.16 |

*Tabella 2.5 – EFE delle due azioni quando la stanza è vicina al target*

Ora conviene **spegnere**: continuare a scaldare porterebbe la temperatura oltre il target. Il costo quadratico produce quindi in modo naturale un comportamento di **regolazione**: l'agente accende quando è sotto il target e spegne quando sta per superarlo, senza che nessuno abbia scritto una regola del tipo "se T < 20 accendi".

> [!TIP]
> **Prova tu.** Nella [versione interattiva](https://sookyura.github.io/Un-tutorial-in-quattro-implementazioni/Capitolo2-costo.html) puoi cambiare temperatura, target e precisione γ e vedere come cambia la scelta dell'agente.

[![Grafico interattivo del costo quadratico](./Image/anteprima_capitolo2.png)](https://sookyura.github.io/Un-tutorial-in-quattro-implementazioni/Capitolo2-costo.html)

## 2.5.2 A cosa serve il termine epistemico

Il termine pragmatico da solo guarda solo **dove** l'agente prevede di trovarsi. Il termine epistemico aggiunge un'altra domanda: **quanto è sicuro** di quella previsione?

Per capire il suo effetto facciamo il contrario di quanto fatto nella [sezione 2.5.1](#251-il-termine-pragmatico-regolare-la-temperatura): lasciamo uguale per tutte le azioni il termine pragmatico e facciamo cambiare solo quello epistemico. Supponiamo che l'agente debba scegliere ogni quanto leggere il sensore. Leggere il sensore non cambia la temperatura della stanza, quindi entrambe le opzioni portano alla stessa temperatura prevista e allo stesso costo pragmatico. L'unica differenza è quanto l'agente sarà incerto dopo l'azione, cioè la varianza prevista:

| Azione | Varianza prevista $\sigma^2_{\text{pred}}$ | Termine epistemico $\tfrac{1}{2}\ln \sigma^2_{\text{pred}}$ |
|---|---|---|
| leggere il sensore spesso | 0.5 | **−0.35** |
| leggere il sensore raramente | 2.0 | +0.35 |

*Tabella 2.6 – Contributo del termine epistemico all'EFE*

Leggere il sensore spesso mantiene la credenza più precisa, quindi abbassa la G dell'azione: a parità di temperatura prevista, l'agente preferisce **informarsi** quando questo riduce la sua incertezza, anche se l'azione non cambia la temperatura della stanza.

In pratica i due termini lavorano insieme: il termine pragmatico decide **se scaldare o no**, quello epistemico decide **quanto spesso controllare** se la decisione era giusta.

---

# 2.6 Codice essenziale

La funzione centrale del metodo calcola l'EFE di un'azione a partire dalla credenza prevista dopo quell'azione. Ogni riga corrisponde a un termine della formula della [sezione 2.4.3](#243-lefe-completa):

```python
import numpy as np

def compute_efe_homeostatic(action, target_temp, predicted_mean, predicted_cov):
    # Valore epistemico: meno incertezza prevista = valore più alto
    epistemic_value = -0.5 * np.log(predicted_cov[0, 0] + 1e-6)

    # Costo pragmatico: distanza quadratica (simmetrica) dal target
    predicted_temp = predicted_mean[0]
    pragmatic_cost = (predicted_temp - target_temp) ** 2

    # EFE da minimizzare
    efe = -epistemic_value + pragmatic_cost
    return efe
```

- `predicted_mean` e `predicted_cov` sono la media e la covarianza della credenza dopo la **fase di predizione** del filtro di Kalman ([sezione 2.3.1](#231-Inferenza-con-il-filtro-di-Kalman)), calcolate per l'azione candidata;
- `predicted_cov[0, 0]` è la varianza della temperatura, cioè $\sigma^2_{\text{pred}}(a)$, il primo elemento dello stato;
- `predicted_mean[0]` è la temperatura prevista $\hat{T}(a)$;
- `epistemic_value` corrisponde a $V_{\text{epist}}(a) = -\tfrac{1}{2}\ln \sigma^2_{\text{pred}}(a)$ della [sezione 2.4.2](#242-Il-valore-epistemico);
- `pragmatic_cost` corrisponde al costo quadratico $\big(\hat{T}(a) - T^*\big)^2$ della [sezione 2.4.1](#241-Il-valore-pragmatico);
- il `+ 1e-6` evita di calcolare il logaritmo di zero se la varianza diventa molto piccola.

La selezione dell'azione ripete questo calcolo per ogni azione candidata e sceglie quella con EFE minima. In forma semplificata:

```python
def select_action(belief_mean, belief_cov, target_temp, actions, gamma=1.0):
    efe_values = []
    for action in actions:
        # 1. Predizione di Kalman: dove sarà la temperatura se eseguo l'azione?
        pred_mean, pred_cov = kalman_predict(belief_mean, belief_cov, action)
        # 2. EFE dell'azione
        efe_values.append(compute_efe_homeostatic(action, target_temp, pred_mean, pred_cov))

    efe_values = np.array(efe_values)
    # 3. Softmax (sezione 1.6.1) e scelta deterministica (sezione 1.6.3)
    probs = np.exp(-gamma * efe_values) / np.sum(np.exp(-gamma * efe_values))
    return actions[np.argmax(probs)], probs
```

La funzione segue esattamente i passi 3 e 4 del ciclo:

1. Per ogni azione, la funzione `kalman_predict` applica la fase di predizione del filtro di Kalman e restituisce la credenza prevista;
2. Su quella credenza si calcola l'EFE con `compute_efe_homeostatic`;
3. I valori di EFE vengono trasformati in probabilità con la softmax e si sceglie l'azione più probabile, cioè quella con EFE minima.

La funzione restituisce anche le probabilità `probs`, utili da registrare per analizzare quanto l'agente era convinto di ciascuna scelta.

---

# 2.7 Difficoltà di implementazione

Il metodo è il più semplice dei quattro, ma qualche scelta richiede attenzione:

- Nessun training. L'agente funziona bene dal primo istante: non c'è una fase iniziale in cui si comporta male mentre impara. È il vantaggio principale del metodo;
- Il modello del mondo va scritto a mano. Le matrici $A$ e $B$ della dinamica e i rumori $\Sigma_w$ e $\sigma_v^2$ vanno scelti da chi progetta l'agente. Se sono sbagliati, la credenza sarà imprecisa e lo saranno anche le previsioni usate nell'EFE.
- Il bilanciamento tra i due termini. Il valore epistemico è un logaritmo di una varianza, il costo pragmatico è in gradi al quadrato: sono grandezze con scale diverse. Se uno dei due domina sempre, l'agente diventa solo "curioso" o solo "regolatore". Nel codice il peso è implicitamente 1 per entrambi, ma in pratica può servire un coefficiente che li bilanci, equivalente a scegliere la tolleranza $\sigma_C$ delle preferenze.
- Stabilità numerica. Il logaritmo della varianza richiede un piccolo valore aggiunto (1e-6) per evitare problemi quando la varianza tende a zero.

---

# 2.8 Risultati e limiti

## 2.8.1 Come si comporta l'agente

L'agente omeostatico è stato testato in una simulazione di un'ora (3600 secondi), in cui la temperatura esterna cambia con le stagioni e l'agente dispone di un budget energetico limitato: ogni volta che accende il riscaldamento consuma una parte del budget, e se lo esaurisce la simulazione termina.

Per valutare il comportamento dell'agente si usa anche una **ricompensa esterna**, che l'agente non conosce e non usa per decidere: serve solo a chi analizza i risultati per misurare quanto bene ha lavorato. La ricompensa assegna +0.3 a ogni passo in cui la temperatura è nella zona di comfort (±2 °C dal target), −0.5 quando è fuori e −0.2 ogni volta che il riscaldamento è acceso.

| Metrica | Risultato |
|---|---|
| Tempo di funzionamento | 3601 s, cioè tutta la simulazione, senza esaurire il budget |
| Tempo nella zona di comfort (±2 °C) | 51.5% |
| Budget residuo | €58.80 |
| Ricompensa totale | +241.8 |

*Tabella 2.7 – Risultati dell'agente omeostatico*

L'agente riesce a completare tutta la simulazione **senza esaurire il budget**: scalda quando la stanza è sotto il target e spegne quando sta per superarlo, come visto nell'esempio della sezione 2.5, evitando sprechi. Tutto questo **dal primo istante**, senza nessuna fase di apprendimento: le preferenze sono già scritte nel costo quadratico, quindi l'agente non deve scoprire per tentativi cosa è buono e cosa no.

## 2.8.2 Limiti del metodo

I risultati sono buoni perché in questo scenario il costo quadratico descrive bene l'obiettivo: essere troppo caldi o troppo freddi è ugualmente sbagliato. Quando questa ipotesi non vale, emergono i limiti del metodo:

- **Simmetria.** Il costo quadratico penalizza allo stesso modo le deviazioni sopra e sotto il target. Se essere troppo caldi fosse molto più grave che essere troppo freddi, l'agente non potrebbe accorgersene;
- **Target fisso e noto.** L'agente deve sapere in anticipo dove vuole andare. Se l'obiettivo non è noto o cambia in modo non previsto, il metodo non ha modo di adattarsi;
- **Forma del costo fissa.** Non può rappresentare preferenze più complesse, come penalità che crescono in modo esponenziale, soglie oltre le quali il danno è grave o bonus per la stabilità nel tempo;
- **Valore epistemico approssimato.** La varianza prevista è un'approssimazione dell'information gain: funziona bene con credenze gaussiane, ma non misura direttamente quanto un'osservazione farebbe cambiare idea all'agente.

Questi limiti sono il punto di partenza dei metodi successivi. In particolare, il metodo estrinseco del Capitolo 4 sostituisce il costo quadratico con un valore appreso dall'esperienza, in grado di catturare preferenze asimmetriche o non note a priori. Il confronto diretto tra i quattro metodi è presentato nel Capitolo 6.

---

# 2.9 Riepilogo

La [Tabella 2.8](#tabella-28) riassume le caratteristiche principali del metodo omeostatico.

<a id="tabella-28"></a>

| | Metodo omeostatico |
|---|---|
| **Passo modificato** | EFE, parte pragmatica |
| **Valore pragmatico** | costo quadratico della distanza dal target, $(\hat{T} - T^*)^2$ |
| **Serve training?** | No |
| **Punti di forza** | semplice, immediato, efficiente, interpretabile |
| **Limiti** | preferenze simmetriche, target fisso e noto a priori |
| **Quando usarlo** | obiettivo chiaro e ben definito, deviazioni ugualmente gravi in entrambe le direzioni, risorse computazionali limitate |

*Tabella 2.8 – Riepilogo del metodo omeostatico*

Il metodo omeostatico è il punto di partenza della prima coppia di metodi, quelli che modificano il **valore pragmatico**: il [Capitolo 4](./Capitolo%204.md) userà lo stesso termostato e lo stesso filtro di Kalman, ma sostituirà il costo quadratico con un valore appreso dall'esperienza, superando proprio il limite della simmetria. Prima, però, il [Capitolo 3](./Capitolo%203.md) affronta l'altro passo del ciclo che i metodi possono modificare, l'**inferenza**: le preferenze restano fisse, come in questo capitolo, ma l'attenzione si sposta su come l'agente aggiorna le proprie credenze quando gli stati sono discreti.
