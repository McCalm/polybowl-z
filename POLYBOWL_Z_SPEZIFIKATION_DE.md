# PolyBowl-Z: Integer Tetrahedron Ensemble with Asymmetric Shift-Resonance
## Formale Mathematische & Architektonische Spezifikation (`v1.0.0-spec`)

**Autor:** Robin Heilos (`McCalm`)  
**Veröffentlichungsdatum:** 26. Dezember 2026  
**Forschungsursprung:** Begonnen am 22. November 2026 (*„Brainstorming, Forschungsarbeit und Projekt ‚mathematische Kompression‘“*)  
**Lizenz:** Creative Commons Namensnennung - Nicht-kommerziell - Weitergabe unter gleichen Bedingungen 4.0 International (**CC BY-NC-SA 4.0**) — Jede kommerzielle Nutzung bedarf einer vorherigen schriftlichen Lizenzvereinbarung mit dem Autor.

---

## 1. Einführung, Forschungsursprung & Problemstellung

### 1.1 Ursprung & Chronologie
Das geometrische Grundkonzept einer 4-Knoten-Tetraeder-Entscheidungspyramide, die ausschließlich in reiner Ganzzahl-Arithmetik (`Z`) arbeitet, entstand als integraler Bestandteil des ursprünglichen Forschungs- und Arbeitsprotokolls des Autors mit dem Titel *„Brainstorming, Forschungsarbeit und Projekt ‚mathematische Kompression‘“* (begonnen am **22. November 2026**). Aus diesen grundlegenden Aufzeichnungen entwickelten sich sowohl eine produktive Echtzeit-Pipeline-Steuerung (validiert innerhalb der verlustfreien Kompressions-Engine **enshark** `v2.1.0-beta`) als auch diese allgemeine, domänenunabhängige neuronale Architekturspezifikation: **PolyBowl-Z**.

### 1.2 Grenzen von Fließkomma- & herkömmlich quantisierten Netzen
Moderne neuronale Inferenz-Engines stützen sich fast durchweg auf `IEEE-754`-Fließkommaformate (`FP32`, `FP16`, `BF16`) oder hybride `INT8`-Verfahren, die Zwischensummen weiterhin in Fließkomma-Akkumulatoren dequantisieren. Über heterogene Prozessorarchitekturen hinweg (`x86-64`, `ARM64`, `RISC-V` sowie eingebettete Mikrocontroller) führt dies zu drei strukturellen Nachteilen:
1. **Plattformübergreifender Nicht-Determinismus:** Unterschiede bei `FMA`-Rundungen (*Fused Multiply-Add*), SIMD-Reduktionsreihenfolgen und denormalisierten Zahlen führen auf verschiedenen Prozessoren zu abweichenden Ergebnissen.
2. **Neuronen-Kollaps bei abgeschnittenen Ganzzahl-Aktivierungen:** Klassische Ganzzahl-`ReLU` (`max(0, x)`) setzt alle negativen Aktivierungen auf Null und schaltet Neuronen bei gegenläufigen Eingangssignalen dauerhaft stumm („Dying ReLU“), sofern keine Fließkomma-Alternativen (`GELU`/`SiLU`) verfügbar sind.
3. **Hardware- & Speicher-Overhead:** Die Abhängigkeit von Fließkomma-Einheiten (`FPU`), Vektorbeschleunigern oder externem `VRAM` erschwert den Einsatz in deterministischen Echtzeit-, Embedded- und L1/L2-Cache-residenten Regelkreisen.

**PolyBowl-Z** löst alle drei Einschränkungen durch die Verbindung eines **3-Simplex-Tetraeder-Ensembles**, einer **asymmetrischen stückweise linearen Shift-Resonanz-Aktivierung (`phi_Bowl`)**, **strikter Hardware-Invarianz-Regeln für feste Ganzzahlbreiten** sowie eines **dissipativen kausalen `Z^4`-Datenstrom-Staffelstabs**.

---

## 2. Formale Hardware-Invarianz-Bedingungen (Reine Ganzzahl-Arithmetik `Z`)

Um eine **zu 100 % bitidentische Registerausführung** über `x86-64`, `ARM64`, `RISC-V` und jede beliebige 32/64-Bit-Ganzzahl-`ALU` hinweg zu garantieren, muss jede Implementierung von **PolyBowl-Z** drei formale Bedingungen erfüllen:

1. **Zweierkomplement-Darstellung mit festen Bitbreiten:**
   Alle Parameter, Aktivierungen und Zwischen-Akkumulatoren verwenden ausschließlich exakte Standard-Ganzzahltypen nach `<stdint.h>` (`int16_t` / `int32_t` für Gewichte und Aktivierungen; `int64_t` für Skalarprodukt-Akkumulatoren), wodurch plattformabhängige Breiten von `int` oder `long` ausgeschlossen sind.
2. **Beweisbare Überlauffreiheit (Bounded Accumulators):**
   Bei begrenzten Eingangsmerkmalen `s_i in [0, S_max]` (typischerweise `S_max = 1000`) und begrenzten `Q16`-Festkommagewichten `|W_ji| <= W_max` erfüllt jeder versteckte und ausgehende Akkumulator:

       | sum_{i=0}^{D-1} (W_ji * s_i) + b_j |  <=  D * W_max * S_max + |b_j|  <<  2^63 - 1

   wodurch ein vorzeichenbehafteter Ganzzahl-Überlauf (*Signed Integer Overflow*) mathematisch ausgeschlossen ist.
3. **Arithmetische Rechtsshifts auf positiven Beträgen:**
   Da das Rechtsverschieben negativer vorzeichenbehafteter Ganzzahlen (`x >> k`) in C/C++ implementierungsabhängig ist, werden alle Shifts im negativen Zweig ausschließlich auf negierten positiven Beträgen ausgeführt:

       -((-x) >> k)    für x <= 0

   was auf jedem Zielprozessor ein identisches Abrunden des Betrags garantiert.

---

## 3. Asymmetrische Stückweise Lineare Shift-Resonanz (`phi_Bowl`)

### 3.1 Mathematische Definition
Für jeden Voraktivierungs-Akkumulator `x in Z` ist die Aktivierungsfunktion der versteckten Schicht `phi_Bowl : Z -> Z` definiert als:

    phi_Bowl(x) =  x                              für x > 0
    phi_Bowl(x) = -((-x) >> 4) = -floor((-x)/16)  für x <= 0

### 3.2 Analytische Eigenschaften
Physikalisch analog zu einem gedämpften akustischen Resonator nach einer Impulsanregung besitzt `phi_Bowl(x)` drei gezielte mathematische Eigenschaften:
1. **Unverstärkter Vorwärtsdurchgang (`x > 0`):** Positive Strukturtreffer passieren ungedämpft mit Steigung `1`.
2. **Nullpunkt-Rauschfilter-Totzone (`x in [-15, 0]`):** Da `floor((-x)/16) = 0` für `0 <= -x <= 15` gilt, wird schwaches Nullpunkt-Rauschen sauber auf `0` geklemmt und verunreinigt keine nachfolgenden Linearkombinationen.
3. **Multiplikationsfreie `2^-4`-Resonanzsteigung (`x <= -16`):** Für alle `x <= -16` bleibt das Neuron mit einer garantierten Reststeigung von `1/16 = 2^-4` aktiv, wodurch das Problem sterbender Neuronen („Dying ReLU“) durch eine einzige Bit-Shift-Instruktion vollständig vermieden wird.

![Abbildung 1](images/abb_01.png)

*Abbildung 1: Vergleich zwischen klassischer Ganzzahl-ReLU (`max(0, x)`) mit toter Zone und der asymmetrischen Shift-Resonanz-Aktivierung `phi_Bowl(x)` von PolyBowl-Z mit `[-15, 0]`-Rauschfilter und `1/16`-Resonanzsteigung.*

---

## 4. 3-Simplex-Tetraeder-Ensemble-Topologie (`NEG — NEU — POS -> APEX`)

### 4.1 Domänenunabhängiger Physik-Sensorvektor (`s in Z^D`)
Anstatt externe Metadaten, Dateiendungen oder Container-Header auszuwerten, verarbeitet **PolyBowl-Z** einen `D`-dimensionalen Vektor quantisierter Ganzzahl-Signalbeschreiber `s = (s_0, s_1, ..., s_{D-1})^T in Z^D`, der die innere Strukturphysik eines Signals erfasst (darunter Entropie-Gradienten mehrerer Ordnungen, diskrete Krümmungen 1. und 2. Ordnung, dominante räumliche oder zeitliche Taktperioden, Bit-Ebenen-Varianz sowie Stationarität über aufeinanderfolgende Zeitfenster).

### 4.2 Basis-Simplex-Experten (`2-Simplex`-Fundament)
Drei unabhängige Ganzzahl-Perzeptrons (`D -> H -> K` mit `Q16`-Festkommagewichten) bilden die dreieckige Grundfläche eines 3D-Tetraeders, wobei jeder Experte auf ein eigenes Strukturregime spezialisiert ist:
* **`NODE_NEG` (Konservativer / Kontinuierlicher Wellen-Knoten):** Mit erhöhter Strafe gegenüber falsch-positiver Komplexität trainiert; modelliert glatte Wellenformen sowie kontinuierliche Werteverläufe und wirkt als intrinsische Risikobremse.
* **`NODE_NEU` (Gleichgewichts- / Hybrid-Übergangsknoten):** Modelliert gemischte Datenregime, strukturelle Grenzübergänge und Ströme mittlerer Entropie.
* **`NODE_POS` (Explorativer / Diskreter Symbol-Knoten):** Modelliert hochgeordnete symbolische Muster, strukturierte Text- und Code-Takte sowie diskrete Strukturimpulse.

Für jeden Basisknoten `v in {NEG, NEU, POS}` und jede Kandidatenaktion `a in {0, ..., K-1}` gilt:

    h^(v)     = phi_Bowl( (W_1^(v) * s + b_1^(v)) >> 16 )   in Z^H
    y_hat^(v) = (W_2^(v) * h^(v) + b_2^(v)) >> 16           in Z^K

### 4.3 Nicht-lineare Spitzen-Synthese (`3-Simplex`-Anhebung über `NODE_APEX`)
Anstatt einen flachen linearen Durchschnitt auf der 2-Simplex-Grundfläche zu bilden, hebt der vierte Knoten (**`NODE_APEX`**) die Entscheidungsoberfläche über `Q10`-Ganzzahl-Metagewichte (`w_neg, w_neu, w_pos, w_pen >= 0`, skaliert mit `2^10 = 1024`) und einen **nicht-linearen asymmetrischen Risiko-Kopplungsterm** in die dritte Dimension (zu einem geschlossenen **3-Simplex / Tetraeder**):

    Delta_risk(a) = max(0, y_hat_a^(NEU) - y_hat_a^(NEG))

    y_a^(APEX) = ( w_neg * y_hat_a^(NEG)
                 + w_neu * y_hat_a^(NEU)
                 + w_pos * y_hat_a^(POS)
                 - w_pen * Delta_risk(a) ) >> 10

Sobald der neutrale oder explorative Zweig aggressive Gewinne vorhersagt (`y_hat_a^(NEU) > y_hat_a^(NEG)`), die vom konservativen Wellen- und Risiko-Experten (`NODE_NEG`) nicht bestätigt werden, wird `Delta_risk(a)` strikt positiv und dämpft `y_a^(APEX)` proportional ab.

![Abbildung 2](images/abb_02.png)

*Abbildung 2: Das **PolyBowl-Z** 3-Simplex-Tetraeder-Ensemble (`NODE_NEG`, `NODE_NEU`, `NODE_POS` -> `NODE_APEX`), das eine 2D-Basis aus drei spezialisierten `Q16`-Ganzzahl-Experten über `Q10`-Metagewichte und nicht-lineare Risiko-Kopplung in einen 3D-Konsens anhebt.*


---

## 5. Dissipativer `Z^4` Kausaler Datenstrom-Staffelstab (`Baton_t`)

### 5.1 Sequenzielles Impuls-Dämpfungs-Gedächtnis
In fortlaufenden Datenströmen (wie Sensor-Telemetrie, Netzwerkpaketflüssen oder blockweisen Dateiströmen) verwirft eine isolierte Einzelbetrachtung jedes Fensters wertvolle Regime-Kontinuität, während klassische rekurrente Fließkomma-Zustände (`RNN` / `LSTM` / `GRU`) erneut Rundungsabweichungen und hohen Speicherbedarf einführen.

**PolyBowl-Z** löst die sequenzielle Zustandsführung über einen kompakten **4-dimensionalen kausalen Ganzzahl-Staffelstab** `Baton_t = (E_res, L_last, C_streak, M_stationarity)^T in Z^4`, der streng vorwärtsgerichtet von Fenster `t - 1` an Fenster `t` übergeben wird:

1. **`E_res` (Dissipative Resonanz-Energie):** Sammelt strukturelle Impulsenergie an, sobald aufeinanderfolgende Fenster kohärente Struktur aufweisen (`Delta_gain > 0`), und klingt bei ausbleibender Anregung über ganzzahlige Shift-Dämpfung (`E_res <- E_res - (E_res >> 2)`) dissipativ ab, bis sie auf stationärem Rauschen sanft wieder auf `0` zurückkehrt.
2. **`L_last` (Letzte effektive Rollout-Tiefe):** Speichert die tatsächlich erreichte mehrstufige Kompositionstiefe von Fenster `t - 1` und liefert einen unmittelbaren Erwartungswert für Fenster `t`.
3. **`C_streak` (Zähler stabiler Regime-Folgen):** Zählt aufeinanderfolgende Fenster mit demselben dominanten Strukturregime und sättigt bei einer festen Obergrenze `C_max`, um unbegrenztes Zustandswachstum auszuschließen.
4. **`M_stationarity` (Sensor-Abstand über Zeitfenster):** Misst die begrenzte ganzzahlige L1-Distanz zwischen aktuellen und vorherigen Physik-Sensorbeschreibern (`||s_t - s_{t-1}||_1`) und signalisiert plötzliche Phasenübergänge oder Regimewechsel.

![Abbildung 3](images/abb_03.png)

*Abbildung 3: Sequenzielle Zustandsführung über den dissipativen kausalen `Z^4`-Datenstrom-Staffelstab (`E_res`, `L_last`, `C_streak`, `M_stat`) über aufeinanderfolgende Fenster zusammen mit der monoton gewinnbegrenzten Abbruchgarantie (`T_steps <= min(D_max, floor(G_max / tau_min))`).*

---

## 6. Monoton Gewinnbegrenzter Abbruch & Autonomie-Budgets

### 6.1 Iterative Mehrstufige Aktionskomposition
Arbeitet **PolyBowl-Z** als sequenzieller Entscheidungs- oder Transformations-Controller, wählt das Netz schrittweise Kandidatenaktionen `a_1, a_2, ..., a_d` bis zu einem konfigurierbaren **Autonomie-Tiefenbudget** `D_max` (beispielsweise `D_max in {4, 8, 16}` je nach Latenz- und Gründlichkeitsvorgabe).

### 6.2 Formale Abbruchgarantie (Monotone Gain-Bounded Termination)
Um eine deterministische, endliche Laufzeit zu garantieren und unproduktives Schwingen auszuschließen, unterliegt die mehrstufige Suche dem Prinzip des **monoton gewinnbegrenzten Abbruchs** (*Monotone Gain-Bounded Termination*):

1. **Strikte Mindestgewinn-Schwelle (`tau_min > 0`):** Ein Kandidatenschritt `t + 1` wird genau dann akzeptiert, wenn sein Netto-Zielgewinn `G_{t+1}` den vorherigen Zustand `G_t` um mindestens `tau_min` (z. B. `tau_min = 2` Einheiten) übertrifft:

       G_{t+1} - G_t >= tau_min > 0

2. **Fester Tiefenhorizont (`D_max`):** Die Iteration endet spätestens und bedingungslos bei `t = D_max`.
3. **Beweis der endlichen Schrittzahl:** Da der Zielgewinn `G_t` nach oben durch den endlichen Informationsgehalt `G_max` des Eingabefensters begrenzt ist und in jedem akzeptierten Schritt um mindestens `tau_min >= 1` steigen muss, ist der Abbruch mathematisch garantiert nach höchstens:

       T_steps <= min( D_max, floor(G_max / tau_min) )

   wodurch Endlosschleifen oder nicht-konvergierende Suchpfade konstruktionsbedingt ausgeschlossen sind.


---

## 7. Kryptographischer Determinismus & Gewichtsmatrix-Zertifizierung

Da jeder Inferenzdurchlauf von **PolyBowl-Z** ausschließlich über Ganzzahlen fester Bitbreite (`int16_t` / `int32_t` / `int64_t`) ausgeführt wird, bildet sich ein trainierter Parametertensor `Theta` deterministisch auf einen eindeutigen kryptographischen Prüfcode ab:

    Digest(Theta) = SHA-512( Header || W_1^(NEG) || b_1^(NEG) || ... || W_meta^(APEX) )

Daraus ergeben sich zwei formale Verifikationseigenschaften, die in Fließkomma-Systemen nicht erreichbar sind:
1. **Manipulationssichere Parameter-Versiegelung:** Jede einzelne Bit-Änderung an einem Expertengewicht oder Meta-Kopplungskoeffizienten macht das `SHA-512`-Zertifikat bereits vor der Ausführung ungültig.
2. **Reproduzierbare plattformübergreifende Zertifizierung:** Bei identischen Eingangsbeschreibern `s in Z^D` und zertifizierten Gewichten `Digest(Theta)` erzeugt jede konforme Ganzzahl-Implementierung auf `x86-64`, `ARM64` oder `RISC-V` garantiert bitidentische Ausgangsbewertungen `y^(APEX) in Z^K`.

---

## 8. Referenz-Validierung, Anwendungsfelder & Zitation

### 8.1 Referenz-Machbarkeitsbeweis (`enshark v2.1.0-beta`)
Die **PolyBowl-Z**-Architektur wurde produktiv als autonome Pipeline-Steuerung innerhalb der verlustfreien Kompressions-Engine **[enshark](https://github.com)** (`v2.1.0-beta`) validiert – instanziiert mit `D = 36` Physik-Sensoren, `H = 64` versteckten Shift-Resonanz-Einheiten pro Experte und `K = 162` kanonischen Transformationsaktionen (`~407 KB` Gesamt-Parameterfußabdruck, vollständig L2-Cache-resident). In diesem Einsatz klassifiziert **PolyBowl-Z** die rohe Bytestrom-Physik über heterogene Domänen hinweg (mehrsprachige Texte, Quellcode, ausführbare Binärdateien, tabellarische Telemetrie, 3D-Meshes und Fließkomma-Gewichtstensoren) und komponiert mehrstufige bijektive Pipelines in Echtzeit mit `0` Fließkomma-Operationen und `0` GPU-Speicher.

### 8.2 Weitere Anwendungsfelder & Architektonische Fähigkeiten
Über die adaptive Datenkompression hinaus lässt sich die domänenunabhängige **PolyBowl-Z**-Architektur unmittelbar auf folgende Bereiche übertragen:
* **Industrielle & Eingebettete Echtzeit-Steuerung (SPS / Edge-Mikrocontroller):** Deterministische Sensorfusion und Anomalie-Routing auf reinen Ganzzahl-Prozessoren ohne `FPU`.
* **Hochdurchsatz-Netzwerk- & Telemetrie-Inspektion:** Paket- und Datenfluss-Klassifikation mit Leitungsgeschwindigkeit innerhalb von CPU-L1/L2-Caches bei fest begrenzter Maximal-Latenz.
* **Sicherheitskritische & Auditierbare Entscheidungssysteme (`SHA-512` + Intrinsische Erklärbarkeit):** Da die Einzelstimmen aller drei Basis-Experten (`y^(NEG)`, `y^(NEU)`, `y^(POS)`) sowie der exakte Risiko-Dämpfungsterm (`Delta_risk`) in jedem Schritt direkt ablesbar sind, bietet **PolyBowl-Z** eine eingebaute Entscheidungstransparenz („White-Box-Konsens“) zusammen mit einer `SHA-512`-Modellzertifizierung.
* **Leichtgewichtige On-Device-Anpassung (`Q10` / `Q16` Integer-Margin-Tuning):** Ohne Fließkomma-Backpropagation auf Edge-Hardware lassen sich eingesetzte Instanzen schnell an lokale Betriebsregime anpassen, indem lediglich die vier `Q10`-Spitzen-Metagewichte (`w_neg, w_neu, w_pos, w_pen`) kalibriert oder begrenzte Ganzzahl-Margin-Korrekturen angewendet werden.
* **Hierarchische & Rekursive Tetraeder-Kaskadierung (Selbstähnliche Skalierung):** Da jede Spitzenausgabe `y^(APEX) in Z^K` in exakt demselben begrenzten Festkomma-Ganzzahlraum liegt wie die Basiseingänge, lassen sich mehrere **PolyBowl-Z**-Tetraeder hierarchisch kaskadieren – indem die `NODE_APEX`-Ausgaben dreier spezialisierter Unter-Pyramiden (z. B. Mikro-, Meso- und Makro-Analysatoren) direkt in die Basisknoten (`NODE_NEG`, `NODE_NEU`, `NODE_POS`) eines übergeordneten Meta-Tetraeders eingespeist werden, wobei die bitidentische Hardware-Invarianz über alle Ebenen erhalten bleibt.

### 8.3 Hinweis zur Dokumentation & Qualitätssicherung
Diese Spezifikation und alle zugehörigen Diagramme wurden mit größter Sorgfalt erstellt und geprüft, um die mathematischen Grundlagen von **PolyBowl-Z** so klar und präzise wie möglich darzustellen. Da sich theoretische Dokumentationen kontinuierlich weiterentwickeln, können trotz sorgfältiger Prüfung gelegentliche Tippfehler oder kleinere visuelle Abweichungen nicht vollständig ausgeschlossen werden.

### 8.4 Zitierhinweis für diese Spezifikation
> Heilos, R. (`McCalm`). (2026). *PolyBowl-Z: Integer Tetrahedron Ensemble with Asymmetric Shift-Resonance — Formale Mathematische & Architektonische Spezifikation (`v1.0.0-spec`)*. Begonnen am 22. November 2026 (*„Brainstorming, Forschungsarbeit und Projekt ‚mathematische Kompression‘“*). Lizenziert unter CC BY 4.0. `https://github.com`

---

## 9. Glossar der Mathematischen & Architektonischen Begriffe

| Begriff / Symbol | Fachgebiet | Formale Bedeutung in PolyBowl-Z |
| :--- | :--- | :--- |
| **`Z` (Ganze Zahlen)** | Zahlentheorie | Die Menge aller ganzen Zahlen `{..., -2, -1, 0, 1, 2, ...}`, auf der ausschließlich ohne `IEEE-754`-Fließkommazahlen gerechnet wird. |
| **`Q16` / `Q10` Festkomma** | Rechnerarithmetik | Ganzzahlige Skalierungsformate, die gebrochene Gewichte als ganze Zahlen multipliziert mit `2^16 = 65.536` (`Q16`) bzw. `2^10 = 1.024` (`Q10`) darstellen und über exakte Bit-Shifts (`>> 16`, `>> 10`) auflösen. |
| **`phi_Bowl(x)`** | Aktivierungsfunktion | Asymmetrische stückweise lineare Shift-Resonanz-Aktivierung: lässt positive Werte (`x > 0`) unverstärkt durch (`x`) und bildet nicht-positive Werte (`x <= 0`) über `-((-x) >> 4) = -floor((-x)/16)` ab. |
| **Nullpunkt-Totzone (`[-15, 0]`)** | Signalfilterung | Das 16-stufige Intervall `x in [-15, 0]`, in dem `floor((-x)/16) = 0` gilt, wodurch schwaches Nullpunkt-Rauschen unterdrückt wird, ohne starke Gegenimpulse (`x <= -16`) abzuschalten. |
| **`2-Simplex`-Basis** | Polytop-Geometrie | Die dreieckige 2D-Grundfläche, die von den drei spezialisierten Basis-Experten (`NODE_NEG`, `NODE_NEU`, `NODE_POS`) aufgespannt wird. |
| **`3-Simplex` (Tetraeder)** | Polytop-Geometrie | Das geschlossene 3D-Polytop (4 Ecken, 6 Kanten), das entsteht, sobald `NODE_APEX` die `2-Simplex`-Basis über nicht-lineare Risiko-Kopplung (`Delta_risk`) in die dritte Dimension anhebt. |
| **`Delta_risk(a)`** | Risiko-Kopplung | Nicht-lineare asymmetrische Strafe `max(0, y_hat^(NEU) - y_hat^(NEG))`, die aggressive Aktionsbewertungen dämpft, wenn der konservative Risiko-Experte (`NODE_NEG`) sie nicht bestätigt. |
| **`Baton_t in Z^4`** | Dynamische Systeme | Vierdimensionaler kausaler Ganzzahl-Zustandsvektor `(E_res, L_last, C_streak, M_stat)^T`, der dissipative Impulsenergie und Regime-Kontinuität von Fenster `t - 1` nach Fenster `t` trägt. |
| **Monotone Gain-Bounded Termination** | Algorithmentheorie | Endliche Abbruchgarantie, die für jeden akzeptierten Schritt einen Mindestgewinn `tau_min > 0` innerhalb einer festen Maximaltiefe `D_max` fordert (`T_steps <= min(D_max, floor(G_max / tau_min))`). |
| **Hardware-Invarianz** | Rechnerarchitektur | Garantie, dass feste Ganzzahlbreiten (`int16_t`/`int32_t`/`int64_t`), überlauffreie Schranken und Bit-Shifts auf positiven Beträgen auf `x86-64`, `ARM64` und `RISC-V` bitidentische Ausgaben liefern. |

