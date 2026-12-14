# PSO pe SPP-Ro

Un test mic cu Particle Swarm Optimization pe benchmark-ul de 100 de itemi din licență.

![roiul](figuri/roi.png)

## Ideea

Fiecare model răspunde la 100 de întrebări cu 4 variante și alege varianta cu probabilitatea cea mai mare. Variantele scurte primesc automat o probabilitate mai mare, așa că modelele le aleg des pe ele.

Am încercat o regulă de scorare cu doi parametri:

scor = (C − gama · U) / N^alfa

C este log probabilitatea variantei după situație, U este log probabilitatea variantei fără situație, iar N este lungimea variantei în tokeni. Alfa spune cât normalizăm pe lungime, iar gama cât din probabilitatea variantei luate singure scădem. Cu alfa = 0 și gama = 0 regula este exact cea din licență.

PSO caută valorile lui alfa și gama care dau cea mai mare acuratețe. Fiecare particulă este un punct în acest plan și la fiecare step se mișcă spre cel mai bun punct găsit de ea și spre cel mai bun punct găsit de tot roiul. Am folosit 20 de particule și 30 de step-uri, cu w = 0.73 și c1 = c2 = 1.5.

## Rezultate

| Model | Regula din licență | PSO pe toți itemii | Random search | PSO pe itemi nevăzuți |
|---|---|---|---|---|
| Base-Ro | 0.33 | 0.40 | 0.40 | 0.35 |
| SPP-Ro | 0.31 | 0.36 | 0.35 | 0.29 |
| Filtered-Ro | 0.34 | 0.34 | 0.34 | 0.26 |
| Base-Ro-rewarm | 0.32 | 0.42 | 0.43 | 0.38 |
| SPP-Ro-MT | 0.32 | 0.38 | 0.39 | 0.29 |

Pe itemi nevăzuți, PSO caută pe 80 de itemi și regula găsită e verificată pe ceilalți 20, de 5 ori.

Pe itemii pe care caută, PSO găsește repede o regulă mai bună, în medie cu 6 puncte și cu până la 10. Pe itemi pe care nu i-a văzut, câștigul dispare, deci a învățat mai mult zgomotul celor 100 de itemi decât o regulă reală. Cu doar doi parametri, random search se descurcă la fel de bine. PSO ar conta mai mult dacă am căuta mulți parametri deodată.

Pentru licență asta înseamnă că modelele rămân aproape de nivelul șansei indiferent de regula de scorare.

![convergenta](figuri/convergenta.png)
