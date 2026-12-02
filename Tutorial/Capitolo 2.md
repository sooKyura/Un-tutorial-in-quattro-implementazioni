# EFE con valore pragmatico omeostatico
In questo capitolo vedremo questo primo metodo che è anche il più semplice da implementare. Rispetto al ciclo descritto nel [Capitolo 1 – Figura 1.1](./Capitolo%201.md#figura-11) modifica un solo punto: il modo in cui si calcola il valore pragmatico dell'EFE (passo 3). Le preferenze dell'agente sono fisse e definite a priori: l'agente sa fin dall'inizio quale valore vuole osservare e misura quanto ogni azione lo avvicina a quel valore. Non c'è nessuna fase di apprendimento e nessun parametro da addestrare.

---

# 2.1 L'idea: l'omeostasi

Il termine **omeostasi** viene dalla biologia e indica la capacità di un organismo di mantenere stabili alcune grandezze interne, nonostante i cambiamenti dell'ambiente esterno. Alcuni esempi:

- il corpo umano mantiene la temperatura vicina ai **37 °C**: se fa caldo suda, se fa freddo trema;
- la concentrazione di zucchero nel sangue resta in un intervallo ristretto grazie all'insulina e al glucagone;
- la pressione sanguigna viene regolata continuamente dal sistema nervoso.

In tutti questi casi compaiono sempre tre elementi:

1. un **valore di riferimento** (*set point*), cioè il valore "giusto" della grandezza;
2. una **deviazione**, cioè quanto la grandezza si è allontanata dal riferimento;
3. un'**azione correttiva**, che riporta la grandezza verso il riferimento.

L'organismo non ha bisogno di imparare che 37 °C è la temperatura giusta: è un'informazione già "scritta" nel suo funzionamento. Il suo compito è solo accorgersi delle deviazioni e correggerle.

Questa idea si collega direttamente all'Active Inference. Nella [sezione 1.5](./Capitolo%201.md#15-expected-free-energy-efe) abbiamo visto che le preferenze dell'agente sono descritte dalla distribuzione P(o | C), cioè dalle osservazioni che l'agente deve ricevere per "restare in vita". L'omeostasi ne è il caso più semplice: le osservazioni preferite sono quelle **vicine al valore di riferimento**, e diventano sempre meno desiderabili man mano che ci si allontana.

L'approccio omeostatico traduce questa idea nel modo più diretto possibile:

- il valore di riferimento diventa un **target** $T^*$, noto all'agente fin dall'inizio;
- per ogni azione l'agente prevede dove si troverà la grandezza controllata e valuta quanto la previsione è **vicina al target**: più è vicina, migliore è l'azione;
- la distanza dal target si misura con un **costo quadratico**, per cui essere lontani il doppio costa quattro volte tanto.

Le preferenze sono quindi **fisse**: vengono definite una volta da chi progetta l'agente e non cambiano durante l'esecuzione. Come l'organismo con i suoi 37 °C, l'agente non deve imparare cosa vuole, perché lo sa già.

---

## 2.1.3 Perché un costo quadratico

Per misurare quanto una previsione è lontana dal target si usa il **quadrato della distanza**:

$$C_{\text{prag}}(a) = \big(\hat{T}(a) - T^*\big)^2$$

La scelta non è casuale. Il costo quadratico ha tre proprietà utili:

- **le piccole deviazioni costano poco, quelle grandi molto.** Un errore di 1 °C costa 1, uno di 2 °C costa 4, uno di 4 °C costa 16. L'agente tollera piccole oscillazioni attorno al target, ma reagisce con decisione quando la grandezza si allontana troppo;
- **è simmetrico.** Un grado sopra e un grado sotto il target costano allo stesso modo;
- **corrisponde a preferenze gaussiane.** Come vedremo nella sezione 2.4, il costo quadratico è esattamente ciò che si ottiene scegliendo per P(o | C) una gaussiana centrata sul target. Non è quindi un "trucco" esterno all'Active Inference, ma un caso particolare del valore pragmatico definito nella sezione 1.5.

| Distanza dal target | Costo quadratico |
|---|---|
| 0 °C | 0 |
| 0.5 °C | 0.25 |
| 1 °C | 1 |
| 2 °C | 4 |
| 4 °C | 16 |

*Tabella 2.1 – Come cresce il costo quadratico con la distanza dal target*

# 2.2 Dove si colloca nel ciclo

La Tabella 2.1 mostra come si realizza ogni passo del ciclo in questo metodo. L'unico passo che lo caratterizza è la parte pragmatica dell'EFE; gli altri sono le scelte più semplici compatibili con l'esempio usato.

<a id="tabella-21"></a>

Passo del ciclo	In questo metodo
1. Osservazione	una misura rumorosa della grandezza da controllare (es. la temperatura)
2. Inferenza	credenza gaussiana aggiornata con un filtro di Kalman
3. EFE – epistemico	quanto l'azione riduce l'incertezza prevista
3. EFE – pragmatico	costo quadratico della distanza dal target ← ciò che caratterizza il metodo
4. Azione	l'azione con EFE minima

Tabella 2.1 – Il ciclo dell'Active Inference nel metodo omeostatico

