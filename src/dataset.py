import json
import pandas as pd
from datasets import Dataset

# Dataset actuariel — paires instruction/output
DATASET = [
    # IFRS 17 — Fondamentaux
    {
        "instruction": "Qu'est-ce que le CSM sous IFRS 17 ?",
        "output": "Le CSM (Contractual Service Margin) est une composante du passif d'assurance sous IFRS 17. Il représente le profit non encore acquis sur un groupe de contrats d'assurance. Le CSM est reconnu en résultat au fur et à mesure que les services d'assurance sont rendus. Il est initialement calculé comme la différence entre les primes reçues et la valeur actualisée des flux de trésorerie futurs (BEL) augmentée de l'ajustement pour risque (RA). Le CSM ne peut pas être négatif — si le groupe de contrats est déficitaire, la perte est immédiatement reconnue en résultat."
    },
    {
        "instruction": "Qu'est-ce que le BEL sous IFRS 17 ?",
        "output": "Le BEL (Best Estimate of Liabilities) est la valeur actuelle probable des flux de trésorerie futurs liés aux contrats d'assurance. Il comprend les flux entrants (primes futures) et les flux sortants (sinistres, frais, commissions). Le BEL est calculé comme l'espérance mathématique des flux actualisés avec la courbe des taux sans risque publiée par l'EIOPA. Contrairement aux provisions prudentielles, le BEL ne contient pas de marges de prudence explicites — celles-ci sont capturées séparément dans l'ajustement pour risque (RA)."
    },
    {
        "instruction": "Quelle est la différence entre BBA et PAA sous IFRS 17 ?",
        "output": "Le BBA (Building Block Approach) est le modèle général d'IFRS 17, applicable à tous les contrats d'assurance. Il décompose le passif en trois blocs : BEL, RA et CSM. Le PAA (Premium Allocation Approach) est une simplification du BBA applicable aux contrats de courte durée (≤ 1 an) ou lorsque les résultats sont proches du BBA. Sous PAA, le passif de la période de couverture est calculé comme les primes non acquises (approche similaire à la comptabilité IFRS 4). Le PAA est plus simple à mettre en œuvre mais moins précis pour les contrats complexes."
    },
    {
        "instruction": "Qu'est-ce que le RA (Risk Adjustment) sous IFRS 17 ?",
        "output": "Le RA (Risk Adjustment) ou ajustement pour risque est la compensation qu'un assureur exige pour supporter l'incertitude sur les flux de trésorerie non financiers des contrats d'assurance. Il reflète le degré de dispersion des résultats possibles autour du BEL. IFRS 17 n'impose pas de méthode de calcul spécifique — les assureurs peuvent utiliser la VaR, la TVaR, ou d'autres techniques. Le RA doit être accompagné d'une divulgation du niveau de confiance équivalent. Contrairement au SCR Solvency II, le RA est une mesure comptable et non prudentielle."
    },
    {
        "instruction": "Qu'est-ce que la VFA sous IFRS 17 ?",
        "output": "La VFA (Variable Fee Approach) est une variante du BBA applicable aux contrats d'assurance participatifs directs, typiquement les contrats en unités de compte (UC) avec participation aux bénéfices discrétionnaire. Sous VFA, l'assureur est considéré comme un agent qui gère des actifs sous-jacents pour le compte des assurés. La VFA ajuste le CSM pour refléter les variations de la juste valeur des actifs sous-jacents, réduisant ainsi la volatilité du résultat. Elle est particulièrement utilisée en France pour les contrats d'épargne en UC."
    },
    {
        "instruction": "Comment calcule-t-on le CSM à l'initialisation sous IFRS 17 ?",
        "output": "À l'initialisation d'un groupe de contrats sous IFRS 17, le CSM est calculé comme suit : CSM = Primes reçues - BEL - RA - Frais d'acquisition. Si le résultat est positif, il constitue le CSM initial (profit différé). Si le résultat est négatif, le groupe est dit 'onéreux' (onerous) et la perte est immédiatement comptabilisée en résultat — le CSM est alors nul. Le CSM évolue ensuite chaque période en fonction des intérêts de désactualisation, des écarts d'expérience non financiers, et est amorti au rythme des services rendus."
    },
    {
        "instruction": "Qu'est-ce qu'un groupe de contrats sous IFRS 17 ?",
        "output": "Sous IFRS 17, les contrats d'assurance doivent être regroupés en portefeuilles, puis en groupes pour la comptabilisation. Un groupe de contrats est défini par trois critères : même portefeuille (risques similaires gérés ensemble), même cohorte annuelle (contrats émis dans la même période de 12 mois), et même profitabilité (onéreux dès l'origine, sans risque significatif de devenir onéreux, ou autres). Cette granularité est importante car le CSM ne peut pas être compensé entre groupes déficitaires et bénéficiaires."
    },

    # Solvency II
    {
        "instruction": "Qu'est-ce que le SCR sous Solvency II ?",
        "output": "Le SCR (Solvency Capital Requirement) est l'exigence de capital réglementaire sous Solvency II. Il représente le capital nécessaire pour absorber des pertes exceptionnelles avec une probabilité de 99.5% sur un horizon d'un an (VaR 99.5%). Le SCR couvre les risques de souscription vie, non-vie et santé, les risques de marché (taux, actions, spread, immobilier, change), le risque de contrepartie et le risque opérationnel. Il peut être calculé par la formule standard EIOPA ou par un modèle interne approuvé par le superviseur."
    },
    {
        "instruction": "Quelle est la différence entre SCR et MCR sous Solvency II ?",
        "output": "Le SCR (Solvency Capital Requirement) et le MCR (Minimum Capital Requirement) sont deux niveaux d'exigences de capital sous Solvency II. Le SCR est le capital cible calculé à VaR 99.5% sur 1 an — son non-respect déclenche une intervention précoce du superviseur. Le MCR est un niveau plancher absolu, calculé comme un pourcentage des provisions techniques (entre 25% et 45% du SCR). Le non-respect du MCR est plus grave et peut entraîner le retrait d'agrément. Le MCR est borné entre 25% et 45% du SCR."
    },
    {
        "instruction": "Qu'est-ce que l'ORSA sous Solvency II ?",
        "output": "L'ORSA (Own Risk and Solvency Assessment) est l'évaluation interne des risques et de la solvabilité que chaque assureur doit réaliser sous Solvency II (Pilier 2). Il s'agit d'un processus continu et prospectif qui permet à l'assureur d'évaluer ses besoins en capital au regard de son profil de risque spécifique, de ses stratégies et de son appétit au risque. L'ORSA doit être réalisé au moins annuellement et après tout changement significatif du profil de risque. Il inclut une projection sur le plan d'affaires (généralement 3-5 ans) et des scénarios de stress."
    },
    {
        "instruction": "Comment calcule-t-on le SCR Market sous Solvency II ?",
        "output": "Le SCR Market sous Solvency II agrège plusieurs sous-modules de risque de marché par une formule quadratique utilisant une matrice de corrélation. Les sous-modules sont : SCR Taux (chocs sur la courbe des taux), SCR Actions (choc -39% type 1, -49% type 2), SCR Immobilier (choc -25%), SCR Spread (fonction du rating et de la duration), SCR Change (choc ±25%), et SCR Concentration. La formule d'agrégation est : SCR Market = √(Σᵢⱼ CorrMarketᵢⱼ × SCRᵢ × SCRⱼ). La matrice de corrélation est définie par l'EIOPA dans les actes délégués."
    },
    {
        "instruction": "Qu'est-ce que le Pilier 1, Pilier 2 et Pilier 3 de Solvency II ?",
        "output": "Solvency II est organisé en trois piliers : Le Pilier 1 couvre les exigences quantitatives — calcul du SCR, MCR, valorisation des actifs et passifs en juste valeur (best estimate + RA). Le Pilier 2 concerne la gouvernance et la gestion des risques — système de gouvernance, ORSA, fonction actuarielle, audit interne, gestion des risques. Le Pilier 3 porte sur la transparence et la communication — rapports RSR (Regular Supervisory Report) confidentiels au superviseur et SFCR (Solvency and Financial Condition Report) publics. Les trois piliers visent à assurer la solvabilité et la stabilité financière des assureurs."
    },

    # ALM
    {
        "instruction": "Qu'est-ce que la duration de Macaulay ?",
        "output": "La duration de Macaulay est une mesure de la sensibilité d'un instrument financier aux variations de taux d'intérêt. Elle représente la moyenne pondérée des échéances des flux de trésorerie, où les poids sont les valeurs actualisées de chaque flux rapportées à la valeur totale de l'instrument. Formule : D = Σ(t × PV(CFt)) / P, où t est la date du flux, PV(CFt) est la valeur actuelle du flux à la date t, et P est le prix total. Plus la duration est élevée, plus l'instrument est sensible aux variations de taux."
    },
    {
        "instruction": "Qu'est-ce que le duration gap en ALM assurance ?",
        "output": "Le duration gap est la différence entre la duration de l'actif et la duration du passif d'un assureur. Duration Gap = Duration Actif - Duration Passif × (Passif / Actif). Un gap positif signifie que l'actif est plus sensible aux taux que le passif — une hausse des taux réduit la valeur nette (fonds propres). Un gap négatif indique l'inverse. L'objectif de l'ALM est de minimiser le duration gap pour immuniser le bilan contre les variations de taux. En assurance vie, le passif a généralement une duration longue (10-20 ans), ce qui rend la gestion du gap complexe."
    },
    {
        "instruction": "Qu'est-ce que l'immunisation en ALM ?",
        "output": "L'immunisation est une stratégie ALM qui vise à protéger la valeur nette d'un portefeuille contre les variations de taux d'intérêt. Elle consiste à égaliser la duration de l'actif et du passif (duration gap nul) de sorte que les variations de valeur de l'actif compensent exactement celles du passif en cas de choc de taux. L'immunisation classique suppose des chocs parallèles de la courbe des taux. Pour des chocs non parallèles, on utilise la convexité et les key rate durations. En pratique, l'immunisation parfaite est difficile à atteindre en assurance vie en raison des options implicites dans les contrats (rachats, participations aux bénéfices)."
    },

    # Provisions techniques
    {
        "instruction": "Quelle est la différence entre PM et PSAP en assurance ?",
        "output": "La PM (Provision Mathématique) et la PSAP (Provision pour Sinistres À Payer) sont deux types de provisions techniques en assurance. La PM est spécifique à l'assurance vie — elle représente la valeur actuelle probable des engagements futurs de l'assureur envers les assurés (rentes, capitaux décès, rachats). Elle est calculée actuariellement à partir des tables de mortalité et des taux techniques. La PSAP est utilisée en assurance non-vie et partiellement en vie — elle représente les sinistres survenus mais non encore réglés à la date de clôture, qu'ils soient déclarés (IBNR déclarés) ou non déclarés (IBNR)."
    },
    {
        "instruction": "Qu'est-ce que l'IBNR en assurance non-vie ?",
        "output": "L'IBNR (Incurred But Not Reported) désigne les sinistres survenus avant la date de clôture mais non encore déclarés à l'assureur. Il constitue une partie de la PSAP. Les méthodes de calcul de l'IBNR incluent : la méthode Chain-Ladder (développement des triangles de sinistres), la méthode Bornhuetter-Ferguson (combinaison a priori et chain-ladder), et les modèles GLM stochastiques. L'IBNR est particulièrement important en responsabilité civile et en assurance maladie où les délais de déclaration peuvent être longs. Sous Solvency II, l'IBNR fait partie du BEL non-vie."
    },

    # Embedded Value
    {
        "instruction": "Qu'est-ce que l'Embedded Value en assurance vie ?",
        "output": "L'Embedded Value (EV) est une mesure de la valeur économique d'un assureur vie à un instant donné. Elle comprend deux composantes : l'Adjusted Net Asset Value (ANAV) — la valeur nette comptable ajustée des actifs moins les passifs en vision économique — et la Value In Force (VIF) — la valeur actualisée des profits futurs générés par le portefeuille de contrats en cours. EV = ANAV + VIF. La MCEV (Market Consistent Embedded Value) est une version plus sophistiquée qui valorise les options et garanties financières (TVOG) et utilise des taux d'actualisation de marché. L'EV est utilisée pour valoriser les compagnies d'assurance vie et mesurer la création de valeur."
    },
    {
        "instruction": "Qu'est-ce que le New Business Value (NBV) en assurance vie ?",
        "output": "Le New Business Value (NBV) ou valeur du nouveau business est la valeur actualisée des profits futurs générés par les nouveaux contrats souscrits durant une période donnée. Il mesure la création de valeur par la production nouvelle. NBV = VIF des contrats nouvellement souscrits - Coût du capital immobilisé pour ces contrats. Le NBV Margin est le rapport NBV / Primes APE (Annual Premium Equivalent). Un NBV positif indique que l'assureur crée de la valeur avec sa production nouvelle. Le NBV est un indicateur clé suivi par les analystes financiers pour évaluer la profitabilité des assureurs vie."
    },

    # Python actuariel
    {
        "instruction": "Comment calculer le BEL d'une rente viagère en Python ?",
        "output": """Pour calculer le BEL d'une rente viagère en Python :

``````python
import numpy as np
import pandas as pd

def bel_rente_viagere(age: int, rente_annuelle: float, 
                       taux_actualisation: float, 
                       table_mortalite: pd.DataFrame) -> float:
    '''
    Calcule le BEL d'une rente viagère.
    
    Args:
        age: Age de l'assuré
        rente_annuelle: Montant de la rente annuelle
        taux_actualisation: Taux d'actualisation (courbe EIOPA)
        table_mortalite: Table avec colonnes [age, qx]
    
    Returns:
        BEL de la rente viagère
    '''
    bel = 0.0
    lx = 1.0  # Probabilité de survie initiale
    
    for t, row in table_mortalite[table_mortalite['age'] >= age].iterrows():
        qx = row['qx']
        px = 1 - qx
        
        # Flux actualisé : rente × probabilité survie × facteur actualisation
        flux = rente_annuelle * lx / (1 + taux_actualisation) ** (row['age'] - age)
        bel += flux
        
        lx *= px  # Mise à jour probabilité survie
        
        if lx < 1e-6:  # Arrêt si probabilité négligeable
            break
    
    return bel

# Exemple d'utilisation
table = pd.DataFrame({
    'age': range(60, 121),
    'qx': [0.01 * (1.05 ** i) for i in range(61)]  # Table simplifiée
})

bel = bel_rente_viagere(
    age=65,
    rente_annuelle=10000,
    taux_actualisation=0.03,
    table_mortalite=table
)
print(f'BEL rente viagère : {bel:.2f} €')
`````"""
    },
    {
        "instruction": "Comment calculer la duration modifiée d'une obligation en Python ?",
        "output": """Calcul de la duration modifiée d'une obligation en Python :

````python
import numpy as np

def duration_modifiee(nominal: float, coupon_rate: float, 
                      maturite: int, ytm: float) -> dict:
    '''
    Calcule le prix, la duration de Macaulay et la duration modifiée.
    
    Args:
        nominal: Valeur nominale de l'obligation
        coupon_rate: Taux du coupon annuel
        maturite: Durée en années
        ytm: Yield to maturity (taux actuariel)
    
    Returns:
        dict avec prix, duration Macaulay, duration modifiée
    '''
    coupon = nominal * coupon_rate
    flux = [coupon] * maturite
    flux[-1] += nominal  # Remboursement du nominal à maturité
    
    # Valeurs actualisées
    pv_flux = [cf / (1 + ytm) ** t for t, cf in enumerate(flux, 1)]
    prix = sum(pv_flux)
    
    # Duration Macaulay
    duration_mac = sum(t * pv / prix 
                      for t, pv in enumerate(pv_flux, 1))
    
    # Duration modifiée
    duration_mod = duration_mac / (1 + ytm)
    
    # Sensibilité à +1bp
    sensibilite_1bp = -prix * duration_mod * 0.0001
    
    return {
        'prix': prix,
        'duration_macaulay': duration_mac,
        'duration_modifiee': duration_mod,
        'sensibilite_1bp': sensibilite_1bp
    }

# Exemple OAT 10 ans
result = duration_modifiee(
    nominal=1000,
    coupon_rate=0.03,
    maturite=10,
    ytm=0.035
)

for k, v in result.items():
    print(f'{k}: {v:.4f}')
```"""
    },
]

def creer_dataset(output_path: str = "data/dataset_actuariel.json"):
    """Crée et sauvegarde le dataset actuariel."""
    
    print(f"✅ {len(DATASET)} exemples dans le dataset")
    
    # Format Alpaca pour fine-tuning
    alpaca_format = []
    for item in DATASET:
        alpaca_format.append({
            "instruction": item["instruction"],
            "input": "",
            "output": item["output"]
        })
    
    # Sauvegarde JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(alpaca_format, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Dataset sauvegardé dans {output_path}")
    
    # Stats
    df = pd.DataFrame(DATASET)
    df['len_instruction'] = df['instruction'].str.len()
    df['len_output'] = df['output'].str.len()
    
    print(f"\n📊 Stats dataset :")
    print(f"  Exemples total     : {len(df)}")
    print(f"  Longueur moyenne Q : {df['len_instruction'].mean():.0f} chars")
    print(f"  Longueur moyenne R : {df['len_output'].mean():.0f} chars")
    
    return alpaca_format

if __name__ == "__main__":
    dataset = creer_dataset()
    print("\n📋 Aperçu premier exemple :")
    print(f"Q: {dataset[0]['instruction']}")
    print(f"R: {dataset[0]['output'][:200]}...")
