# Introduzione
L'Active Inference è un framework nato dal Free Energy Principle, sviluppato in ambito neuroscientifico e oggi sempre più usato nell'intelligenza artificiale. Descrive il comportamento di un agente che interagisce con un ambiente incerto. L'idea centrale è che percezione e azione siano due facce dello stesso processo: l'agente mantiene una rappresentazione probabilistica dello stato del mondo, la aggiorna man mano che riceve nuove osservazioni e sceglie le azioni che gli permettono di ridurre l'incertezza e allo stesso tempo di raggiungere gli stati che preferisce.

A differenza degli approcci deterministici basati su regole o soglie fissate a priori, l'Active Inference fornisce un criterio unico per decidere: l'Expected Free Energy (EFE). L'EFE mette insieme due componenti. La componente epistemica spinge l'agente a raccogliere informazione quando è incerto. La componente pragmatica lo spinge verso le osservazioni desiderate. In questo modo il bilanciamento tra esplorazione e sfruttamento non va progettato a mano, perché si forma direttamente dal modello.

In questo tutorial vedremo che non esiste un unico modo di implementare un agente di Active Inference: le scelte principali riguardano due punti del ciclo:

- Come si stima la credenza sugli stati: con un aggiornamento bayesiano esplicito oppure con un modello appreso, come una rete neurale;
- Come si calcola il valore pragmatico: con preferenze fisse definite a priori (omeostatiche) oppure con un valore appreso dall'esperienza tramite reward (estrinseco).

Questo tutorial presenta quattro implementazioni di un agente di Active Inference che coprono queste alternative. Ogni metodo interviene su uno dei due punti del ciclo e mostra un modo diverso di affrontare la stima delle credenze o il calcolo del valore pragmatico. I metodi sono presentati in ordine di difficoltà di implementazione crescente:

1. EFE con valore pragmatico omeostatico;
2. Inferenza esplicita delle credenze tramite aggiornamento bayesiano;
3. EFE con valore pragmatico estrinseco appreso con Temporal Difference Learning;
4. Inferenza ammortizzata tramite rete neurale (PosteriorNet).

Il tutorial è organizzato così: 

- [Capitolo 1](./Capitolo%201.md) Introduzione del ciclo osservazione → inferenza → EFE → azione e i concetti di base: modello generativo, credenza, Variational Free Energy ed Expected Free Energy.
- [Capitolo 2](./Capitolo%202.md) EFE con valore pragmatico omeostatico: il metodo più semplice, in cui le preferenze dell'agente sono fisse e definite a priori. Il valore pragmatico si calcola come costo quadratico della distanza da un target noto, senza nessuna fase di apprendimento. Il metodo è illustrato con l'esempio di un termostato intelligente, con inferenza tramite filtro di Kalman, formule, esempio numerico, codice e limiti.
