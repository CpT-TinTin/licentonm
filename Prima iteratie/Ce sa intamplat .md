azându-mă pe graficele încărcate (graficele de învățare și matricele de confuzie), iată o analiză onestă a performanței modelului tău:

1. Graficele de Învățare (Learning Curves)
Instabilitate Mare: Linia albastră (Training) oscilează violent ("dinți de fierăstrău"). Asta înseamnă că modelul nu reușește să învețe stabil; într-o epocă ghicește bine, în următoarea uită tot.
Underfitting Sever: Acuratețea de validare (linia portocalie) este blocată în jur de 35-37%. Având în vedere că avem 8 clase, un model care ghicește la întâmplare ar avea ~12.5%. Deci modelul face ceva mai bine decât ghicitul, dar nu cu mult.
Loss Constant: Graficul de "Loss" (dreapta) arată că eroarea de validare (portocaliu) scade foarte puțin și apoi stagnează. Modelul s-a "plafonat" extrem de repede.
2. Matricele de Confuzie (Heatmaps)
Acesta este cel mai îngrijorător indicator.

Problema "Toți sunt sănătoși" (Bias):
Uită-te la coloana din stânga a fiecărui grafic (etichetată "0" jos). Este albastru închis peste tot.
Coloana din dreapta ("1") este aproape goală.
Ce înseamnă asta: Modelul a învățat o "scurtătură". Pentru că majoritatea, sau o parte semnificativă, a imaginilor sunt "Normale" sau negative pentru o anumită boală, modelul a decis să prezică NEGATIV (Sănătos/Absent) pentru absolut toată lumea.
Exemplu Concret:
La Cataractă: A prezis corect 2355 de oameni sănătoși. Dar din cei 136 care aveau cataractă, a detectat doar 3 (și a ratat 133).
La Glaucom: A detectat 0 cazuri reale.
Concluzie: Cât de performant este?
În stadiul actual, algoritmul este nefuncțional pentru diagnostic.

Are o acuratețe tehnică de ~37%, dar o sensibilitate (Recall) de aproape 0% pentru boli. Practic, trimite toți pacienții acasă spunându-le că sunt sănătoși, chiar dacă sunt orbi.

De ce se întâmplă asta și cum fixăm? (Pentru discuția din licență)
Aceasta este o problemă clasică de Data Imbalance (Dezechilibru de date).

Setul ODIR are mult mai multe cazuri "Normale" decât boli rare. Modelul este "leneș" și a pariat pe majoritate.
Soluția (Future Work):
Trebuie adăugate Class Weights în antrenare (să penalizăm modelul de 10 ori mai tare dacă ratează o boală decât dacă greșește un om sănătos).
Trebuie crescut numărul de epoci (10 e puțin).
Folosit un model mai puternic (ex: EfficientNet în loc de CNN simplu).
Pentru prezentare: Fii onest. Prezintă aceste grafice ca "Rezultate Baseline" și explică faptul că ai identificat problema dezechilibrului de clase, care este marea provocare în imagistica medicală. Asta arată că înțelegi fenomenul, chiar dacă modelul nu e perfect.