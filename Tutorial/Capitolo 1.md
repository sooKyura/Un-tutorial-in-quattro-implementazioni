# Il ciclo dell'Active Inference
Prima di vedere le quattro implementazioni, è utile capire come funziona un agente di Active Inference nel suo insieme. Questo capitolo descrive il ciclo con cui un agente di Active Inference osserva il mondo, aggiorna le proprie credenze, valuta le azioni possibili e agisce.
Lungo il percorso introdurremo i concetti di base che serviranno in tutto il tutorial: modello generativo, credenza, Variational Free Energy (VFE) ed Expected Free Energy (EFE).

---

# 1.1 Perché non bastano le regole fisse

Il modo più semplice di costruire un agente è fargli decidere con regole fissate a mano sulle osservazioni. Per esempio: "se la vibrazione supera una soglia, attiva un sensore; se la temperatura supera un'altra soglia, attiva il raffreddamento". Un approccio di questo tipo è veloce e trasparente, ma ha due limiti:

- non rappresenta l'incertezza: l'agente non sa distinguere un valore anomalo dovuto a un guasto da uno dovuto al rumore del sensore;
- non ha un criterio per decidere quando informarsi: raccogliere informazione è utile solo se l'agente è incerto, ma una regola fissa non sa quando lo è.

L'Active Inference affronta entrambi i problemi. L'agente mantiene una credenza probabilistica sullo stato del mondo e sceglie le azioni con un unico criterio, che tiene conto sia dell'informazione sia degli obiettivi. A ogni istante t l'agente ripete questo ciclo:

![ciclo_active_inference](./Tutorial/Image/ciclo_active_inference.png)

---

