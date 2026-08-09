# مخطط سير العمل — صوت العميل

تحليل شكاوى المستفيدين، صندوق التنمية العقارية.

```mermaid
flowchart TB
    START([البداية]) --> COLLECT[جمع شكاوى المستفيدين من منصة X]

    COLLECT --> TYPE[تحديد نوع الشكوى]
    COLLECT --> ENTITY[تحديد الجهة المسؤولة]

    TYPE --> Q{الشكوى تخص الصندوق؟}
    ENTITY --> Q

    Q -->|نعم| ROUTE[إسنادها للإدارة المختصة]
    Q -->|لا| OUT[خارج نطاق الصندوق]

    ROUTE --> ANALYZE[تحليل الشكاوى وحساب المؤشرات]
    OUT --> ANALYZE

    ANALYZE --> DASH[لوحة عرض تفاعلية]
    ANALYZE --> INSIGHT[رؤى رئيسية]
    ANALYZE --> ACTION[توصيات تنفيذية]

    DASH --> END([النهاية])
    INSIGHT --> END
    ACTION --> END

    classDef terminal fill:#e6f2e0,stroke:#4e9a3f,stroke-width:2px,color:#2f5c22
    classDef process fill:#e6e4dc,stroke:#8c8579,stroke-width:1.5px,color:#3d3a33
    classDef box fill:#cfe3f7,stroke:#2e7ebb,stroke-width:2px,color:#1f5c99
    classDef decision fill:#fdecd6,stroke:#e08b2a,stroke-width:2px,color:#b5651d

    class START,END terminal
    class COLLECT,ANALYZE process
    class TYPE,ENTITY,ROUTE,OUT,DASH,INSIGHT,ACTION box
    class Q decision

    linkStyle default stroke:#111,stroke-width:2px
```
