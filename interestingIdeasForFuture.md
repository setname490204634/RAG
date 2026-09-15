add combobox with languages and use the selected language in the last prompt before answer generating to force the model to answer in the selected language


add multiple document sets (even though the database should handle unlimited amount of documents), like
documentSets/law-cz
documentSets/law-en
documentSets/law-de
...
then the user would be able to search a more specific set of documents and reduce the chance of finding translations for example or it would narrow the search to a more specific domain. This could also be useful for different automation modes. For example one document set could contain information how to treat domestic clients and another set with information how to treat foreign one. This would make sure the information is not mixed, because the ways of how the client is treated will likely be similar and the distinction between would be hard for the system.
